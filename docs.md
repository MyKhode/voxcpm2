  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export VOXCPM_OPTIMIZE=false
  export VOXCPM_UNLOAD_AFTER_GENERATE=true
  python app.py --port 8808

  uvicorn api.server:app --reload --host 0.0.0.0 --port 8810

  python app.py --port 8808




export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VOXCPM_LOAD_DENOISER=false
export VOXCPM_OPTIMIZE=false
export VOXCPM_UNLOAD_AFTER_GENERATE=true