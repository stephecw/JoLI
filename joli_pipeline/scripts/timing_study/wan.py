"""Wan2.1 RGB+LiDAR: official umT5/VAE, production joint sampler, RGB decode only."""
from pathlib import Path
from .common import measure,repeat


def generation(m,arm,trainer,model,cfg):
    import torch
    import numpy as np
    from PIL import Image, ImageOps
    from accelerate.utils import set_seed
    from precompute_wan_conditions import UMT5,DEFAULT_NEGATIVE
    from generate_val_dual_wan import generate_joint,master_sigmas
    from src.wan_utils import load_wan_vae,wan_encode,wan_decode,pack_wan_latents,unpack_wan_latents
    from src.raxel import compute_raxel_for_entry
    from src.ray_encoding import rgb_token_rays,lidar_token_rays
    from src.range_image import get_ring_lut
    from diffusers.utils import export_to_video
    spec=m['arms'][arm];device=trainer._accelerator.device
    model.eval().to(dtype=torch.bfloat16)
    base=Path(spec['wan_ckpt'])
    def load_encoders():
        return load_wan_vae(ckpt_dir=base,device=device,dtype=torch.float32),UMT5(base,'cpu')
    (vae,text),load=measure(load_encoders)
    view=m['raw']['front'];rg=tuple(spec['rgb_grid']);lg=tuple(spec['other_grid'])
    L=int(np.prod(rg));Ll=int(np.prod(lg));_,elev=get_ring_lut(Path(m['raw']['lut']))
    image=ImageOps.fit(Image.open(view['image']).convert('RGB'),(768,448),method=Image.Resampling.BICUBIC)
    pixels=torch.from_numpy(np.array(image).copy()).permute(2,0,1).float()[None,:,None]/127.5-1
    @torch.no_grad()
    def encode():
        text.model.to(device);text.device=device
        embeds,_,_=text([m['raw']['prompt'],DEFAULT_NEGATIVE]);embeds=embeds.to(device)
        text.model.to('cpu');text.device='cpu'
        first=pack_wan_latents(wan_encode(vae,pixels.to(device)))
        clean=torch.zeros(1,L,64,device=device,dtype=torch.bfloat16)
        if first.shape[1]!=rg[1]*rg[2]:raise RuntimeError('Wrong Wan image0 grid')
        clean[:,:first.shape[1]]=first
        r=compute_raxel_for_entry(view['camera'],height=448,width=768,device=device)
        rx=pack_wan_latents(wan_encode(vae,r.permute(1,0,2,3)[None]/50.)).to(torch.bfloat16)
        if rx.shape!=(1,L,64):raise RuntimeError(f'Wrong Wan raxel grid {rx.shape}')
        rr=rgb_token_rays(view['camera'],*rg)[None].to(device)
        # Mirrors the existing precompute_wan.sh ray recipe (256-up range geometry).
        rl=lidar_token_rays(m['raw']['lidar'],elev,*lg)[None].to(device)
        return clean,embeds[:1],embeds[1:],rr,rl,rx
    master=master_sigmas(m['steps'])
    @torch.no_grad()
    def sample(cond):
        clean,prompt,neg,rr,rl,rx=cond
        g=torch.Generator().manual_seed(m['seed'])
        nr=torch.randn(1,L,64,generator=g).to(device)
        nl=torch.randn(1,Ll,64,generator=g).to(device)
        rgb,_=generate_joint(model,clean,prompt,neg,rr,rl,rx,rg,lg,nr,nl,master,m['guidance'],True,cfg_no_first_frame=True)
        return wan_decode(vae,unpack_wan_latents(rgb,*rg),clamp=True)[0]
    def setup():set_seed(m['seed'])
    from .flops import pipeline_enabled, count_pipeline
    if pipeline_enabled():
        setup()
        video, receipt = count_pipeline(lambda: sample(encode()), arm)
        return dict(pipeline_flops=receipt, frames=57, cameras=1,
                    steps=m['steps'], guidance=m['guidance'], output='RGB only; LiDAR denoised')
    setup();cached=encode()
    ct=repeat(lambda:sample(cached),m['warmup'],m['gen_reps'],setup)
    del cached
    tt=repeat(lambda:sample(encode()),m['warmup'],m['gen_reps'],setup)
    setup();video=sample(encode())
    def export():
        frames=((video.float()+1)/2).clamp(0,1).permute(1,2,3,0).cpu().numpy()
        export_to_video(list(frames),str(Path(m['output'])/'wan_dual.mp4'),fps=12)
    _,export_time=measure(export)
    return dict(generation_cached=ct,generation_total=tt,encoder_load=load,export=export_time,
                width=768,height=448,frames=57,fps=12,cameras=1,steps=m['steps'],guidance=m['guidance'],
                output='RGB only; LiDAR denoised at 57x64x1024',vae_dtype='float32',
                offload='umT5 H2D/D2H inside total; transformer+VAE resident',
                preprocessing='raw image loading/crop outside timing; rays/raxels construction inside total')
