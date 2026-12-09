"""LTX adapter: authoritative trainer graph, production sampler and RGB decoder."""
from pathlib import Path
import sys
from .common import measure, summarize, repeat


def full_time_blocks(n_cams, t_lat, hw, neighbors, time_radius, device=None):
    """Equivalent full-time attention, without repeating identical K/V once per frame.

    This benchmark-only adapter leaves the production implementation untouched. Query
    groups are whole cameras; if all cameras communicate there is one dense SDPA group.
    """
    import torch
    from src.ltx_dual_branch_patch import _groups_with_inv
    if time_radius < t_lat-1:
        raise ValueError('full_time_blocks requires the entire temporal horizon')
    idx=torch.arange(n_cams*t_lat*hw,device=device).view(n_cams,t_lat*hw)
    if neighbors is None or 2*neighbors+1 >= n_cams:
        flat=idx.reshape(1,-1)
        return _groups_with_inv([(flat,flat)])
    qs=[];ks=[]
    for c in range(n_cams):
        cams=[k for k in range(n_cams) if min(abs(c-k),n_cams-abs(c-k)) <= neighbors]
        qs.append(idx[c]);ks.append(idx[cams].reshape(-1))
    return _groups_with_inv([(torch.stack(qs),torch.stack(ks))])


def synthetic_batch(spec, device, dtype, text_dim=4096):
    import torch
    import torch.nn.functional as F
    nc=spec['cameras'];dim=spec.get('latent_dim',128);text_len=spec.get('text_len',256)
    def latent(grid, cameras):
        t,h,w=grid
        shape=(1,cameras,t*h*w,dim) if cameras>1 else (1,t*h*w,dim)
        return dict(latents=torch.randn(shape,device=device,dtype=dtype),
                    num_frames=torch.tensor([t]),height=torch.tensor([h]),width=torch.tensor([w]),
                    fps=torch.tensor([12.]))
    rgb=latent(spec['rgb_grid'],nc);other=latent(spec['other_grid'],1)
    def rays(shape):
        o=torch.zeros(*shape,3,device=device)
        d=F.normalize(torch.randn(*shape,3,device=device),dim=-1)
        return torch.cat([o,d],dim=-1)
    return dict(latents=rgb,lidar_latents=other,
                ray_geom_rgb={'rays':rays(rgb['latents'].shape[:-1])},
                ray_geom_lidar={'rays':rays(other['latents'].shape[:-1])},
                raxel_latents={'latents':torch.randn_like(rgb['latents'])},
                conditions={'prompt_embeds':torch.randn(1,text_len,text_dim,device=device,dtype=dtype),
                            'prompt_attention_mask':torch.ones(1,text_len,device=device,dtype=torch.bool)})


def effective_config(m,arm):
    import yaml
    spec=m['arms'][arm]
    raw=yaml.safe_load(Path(spec['config']).read_text())
    raw['model'].update(load_checkpoint=spec['checkpoint'],resume_from_step=None,
                        load_checkpoint_new_inter_cam=False)
    raw['optimization'].update(batch_size=1,gradient_accumulation_steps=1,ema_enabled=False)
    raw['acceleration'].update(deepspeed_zero_stage=None,compile_with_inductor=False)
    raw['wandb']['enabled']=False
    raw['data'].update(num_dataloader_workers=0,persistent_workers=False)
    raw['output_dir']=str(Path(m['output'])/f'trainer_{arm}')
    raw['conditioning'].update(rgb_drop_p=0.,lidar_drop_p=0.,cfg_uncond_p=0.,
        first_frame_conditioning_p=1.,dual_regime_probs={'rgb_clean':0.,'lidar_clean':0.,'joint':1.,'independent':0.})
    if arm=='wan_dual':raw['model']['wan_ckpt_dir']=spec['wan_ckpt']
    return raw


def build(m,arm):
    from accelerate.utils import set_seed
    from ltxv_trainer.config import LtxvTrainerConfig
    from ltxv_trainer.trainer import LtxvTrainer
    spec=m['arms'][arm]
    cfg=LtxvTrainerConfig(**effective_config(m,arm))
    set_seed(m['seed'])
    trainer,load_time=measure(lambda:LtxvTrainer(cfg))
    trainer._init_timestep_sampler()
    model=trainer._accelerator.unwrap_model(trainer._transformer)
    if spec['cameras']>1:
        model._dual_rgb_inter_cam_neighbors=spec['neighbors']
        model._dual_rgb_inter_cam_time_radius=spec['time_radius']
        model._dual_ring_local_impl='blocks'
        if spec['time_radius']>=spec['rgb_grid'][0]-1:
            # The trainer imports the installed joli_pipeline namespace; the sampler may use src.
            for name in ('joli_pipeline.ltx_dual_branch_patch','src.ltx_dual_branch_patch'):
                __import__(name)
                sys.modules[name].ring_temporal_neighbour_blocks=full_time_blocks
    model._dual_rgb_only=arm=='rgb'
    trainer._training_strategy._lidar_branch_dropped=arm=='rgb'
    return trainer,model,cfg,load_time


def micro(m,arm,trainer,model,cfg):
    import torch
    from accelerate.utils import set_seed
    spec=m['arms'][arm]
    batch=synthetic_batch(spec,trainer._accelerator.device,trainer._amp_dtype)
    strategy=trainer._training_strategy
    set_seed(m['seed'])
    tb=strategy.prepare_batch(batch,trainer._timestep_sampler)
    inputs=strategy.prepare_model_inputs(tb)
    trainer._transformer.train()
    rows={k:[] for k in ('forward','loss','backward')}
    params=trainer._trainable_params
    active=0
    for i in range(m['warmup']+m['micro_reps']):
        for p in params:p.grad=None
        set_seed(m['seed'])
        out,fw=measure(lambda:trainer._transformer(**inputs))
        loss,lt=measure(lambda:strategy.compute_loss(out,tb))
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        _,bw=measure(lambda:trainer._accelerator.backward(loss))
        if i==0:
            active=sum(p.numel() for p in params if p.grad is not None)
            if not active:raise RuntimeError('No parameter received a gradient')
            for p in params:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError('Nonfinite gradient')
        if i>=m['warmup']:
            for k,v in [('forward',fw),('loss',lt),('backward',bw)]:rows[k].append(v)
        del loss,out
    for p in params:p.grad=None
    return dict(**{k:summarize(v) for k,v in rows.items()},active_gradient_parameters=active,
                input_kind='synthetic fixed tensor shapes; diagonal joint regime; clean RGB frame0; no CFG drop',
                gradient_checkpointing=cfg.optimization.enable_gradient_checkpointing,
                optimizer_included=False)


def generation(m,arm,trainer,model,cfg):
    import torch
    import numpy as np
    from PIL import Image, ImageOps
    from accelerate.utils import set_seed
    from generate_val_dual import generate_dual
    from ltxv_trainer.ltxv_utils import encode_prompt,decode_video,pack_latents
    from src.raxel import compute_raxel_for_entry
    from src.ray_encoding import rgb_token_rays,lidar_token_rays
    from src.range_image import get_ring_lut
    spec=m['arms'][arm];device=trainer._accelerator.device;dtype=trainer._amp_dtype
    model.eval()
    # No gradient checkpointing during inference; adapters remain unmerged in all LTX cells.
    vae=trainer._accelerator.unwrap_model(trainer._vae).eval().to(device)
    vae.enable_tiling()
    text=trainer._accelerator.unwrap_model(trainer._text_encoder).eval().to('cpu')
    views=m['raw']['ring'] if spec['cameras']>1 else [m['raw']['front']]
    images=[]
    for v in views:
        image=ImageOps.fit(Image.open(v['image']).convert('RGB'),(768,448),method=Image.Resampling.BICUBIC)
        images.append(torch.from_numpy(np.array(image).copy()).permute(2,0,1).float()[None,:,None]/127.5-1)
    _,elev=get_ring_lut(Path(m['raw']['lut']))
    rg=tuple(spec['rgb_grid']);lg=tuple(spec['other_grid']);L=int(np.prod(rg))
    negative='worst quality, inconsistent motion, blurry, jittery, distorted'
    def vae_encode(pixels,mean=False):
        dist=vae.encode(pixels.to(device=device,dtype=vae.dtype)).latent_dist
        z=dist.mean if mean else dist.sample(generator=torch.Generator(device=device).manual_seed(m['seed']))
        mu=vae.latents_mean.to(z).view(1,-1,1,1,1);std=vae.latents_std.to(z).view(1,-1,1,1,1)
        return pack_latents((z-mu)/std).to(dtype)
    @torch.no_grad()
    def encode():
        text.to(device)
        pe=encode_prompt(trainer._tokenizer,text,m['raw']['prompt'],device=device,dtype=dtype)
        ne=encode_prompt(trainer._tokenizer,text,negative,device=device,dtype=dtype)
        text.to('cpu')
        anchors=[];raxels=[];rays=[]
        for view,pixels in zip(views,images):
            first=vae_encode(pixels)
            if first.shape[1]!=rg[1]*rg[2]:raise RuntimeError('Unexpected image0 latent shape')
            clean=torch.zeros(1,L,128,device=device,dtype=dtype)
            clean[:,:first.shape[1]]=first;anchors.append(clean)
            r=compute_raxel_for_entry(view['camera'],height=448,width=768,device=device)
            z=vae_encode(r.permute(1,0,2,3).unsqueeze(0)/50.,mean=True)
            if z.shape!=(1,L,128):raise RuntimeError(f'Unexpected raxel shape {z.shape}')
            raxels.append(z);del r
            rays.append(rgb_token_rays(view['camera'],*rg).to(device))
        ray_l=(rays[0] if arm=='dual_depth' else
               lidar_token_rays(m['raw']['lidar'],elev,*lg).to(device))
        return dict(rgb_lat=torch.cat(anchors,1),raxel_ctx=torch.cat(raxels,1),
                    rays_rgb=torch.cat(rays,0)[None],rays_lidar=ray_l[None],
                    prompt_embeds=pe['prompt_embeds'],prompt_mask=pe['prompt_attention_mask'],
                    neg_embeds=ne['prompt_embeds'],neg_mask=ne['prompt_attention_mask'])
    @torch.no_grad()
    def sample(conditions):
        # Geometry closures are per-clip; don't turn repetition into an extra warm-cache advantage.
        for key in list(vars(model)):
            if key.endswith('_cache') and ('rre' in key or 'rope' in key):
                delattr(model,key)
        with torch.autocast('cuda',dtype=dtype):
            rgb,_=generate_dual(model,trainer._scheduler,'joint',
                lidar_lat=None,rgb_grid=rg,lidar_grid=lg,fps=12.,
                num_steps=m['steps'],guidance_scale=m['guidance'],
                generator=torch.Generator(device=device).manual_seed(m['seed']),device=device,dtype=dtype,
                num_cameras=spec['cameras'],cfg_no_first_frame=True,cfg_drop_cross_attn=(arm in ('dual_lidar','ring_local_t1')),
                **conditions)
        videos=[]
        for i in range(spec['cameras']):
            video=decode_video(vae,rgb[0,i*L:(i+1)*L],*rg,patch_size=1,patch_size_t=1)[0]
            videos.append(video)
        return videos
    def setup():set_seed(m['seed'])
    from .flops import pipeline_enabled, count_pipeline
    if pipeline_enabled():
        setup()
        videos, receipt = count_pipeline(lambda: sample(encode()), arm)
        if len(videos) != spec['cameras']:
            raise RuntimeError('Wrong decoded camera count')
        return dict(pipeline_flops=receipt, frames=57, cameras=spec['cameras'],
                    steps=m['steps'], guidance=m['guidance'], output='RGB only')
    with torch.no_grad():
        setup();cached=encode()
        cached_t=repeat(lambda:sample(cached),m['warmup'],m['gen_reps'],setup)
        # Free cached GPU conditions during total measurement; no redundant resident cache.
        del cached
        total_t=repeat(lambda:sample(encode()),m['warmup'],m['gen_reps'],setup)
        setup();videos=sample(encode())
    from diffusers.utils import export_to_video
    def export():
        for i,v in enumerate(videos):
            frames=v.permute(1,2,3,0).float().clamp(0,1).cpu().numpy()
            export_to_video(list(frames),str(Path(m['output'])/f'{arm}_view{i}.mp4'),fps=12)
    _,export_time=measure(export)
    return dict(generation_cached=cached_t,generation_total=total_t,export=export_time,
                width=768,height=448,frames=57,fps=12,cameras=spec['cameras'],steps=m['steps'],
                guidance=m['guidance'],output='RGB only',adapters='unmerged',vae_tiling=True,
                offload='T5 H2D/D2H inside total; VAE+transformer resident',
                preprocessing='input files decoded/resized before timing; raw camera geometry built inside total',
                rgb_only_resident_unused_weights=arm=='rgb')


def run(m,phase,arm):
    root=Path(m['root'])
    from .bootstrap import configure_ltx_imports
    configure_ltx_imports(root)
    import torch
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('high')
    trainer,model,cfg,load_time=build(m,arm)
    if phase != 'micro':
        from .flops import attach
        attach(model, arm)
    if phase=='micro':
        result=micro(m,arm,trainer,model,cfg)
    elif arm=='wan_dual':
        from .wan import generation as wan_generation
        result=wan_generation(m,arm,trainer,model,cfg)
    else:
        result=generation(m,arm,trainer,model,cfg)
    return dict(**result,model_load=load_time,recipe=m['arms'][arm],
                total_parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in trainer._trainable_params),
                dtype='bfloat16',tf32=True,effective_config=cfg.model_dump(mode='json'))
