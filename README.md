# AutoDistill GroundedSAM2

It took me a a lot to make a functional and ready to use Autodistill GroundedSAM2 implementation, so here are a few notes of the steps I took to make it work.

## My Environment

- OS: Ubuntu 24.04 (WSL2)
- Python version: 3.12.3
- UV version: 0.8.14
- CUDA version: 12.9
- GPU: RTX 3090 24GB

## OS configuration

1. Update packages `sudo apt update`
2. Install essentials `sudo apt install build-essential`
3. Download CUDA `wget https://developer.download.nvidia.com/compute/cuda/12.9.0/local_installers/cuda_12.9.0_575.51.03_linux.run`
4. Install CUDA `sudo sh cuda_12.9.0_575.51.03_linux.run`
5. Install FFMPEG `sudo apt install ffmpeg`
6. Install PIP `sudo apt install python3-pip`

## Python dependencies

Everything should work just fine by running `uv sync` on this project, but I had these issues beforehand:

1. Autodistill would not download due to an error with flash-attn. I solved this by running `uv add --no-build-isolation autodistill autodistill-grounding-dino autodistill-grounded-sam-2`
2. I got the error "cannot import name 'AdamW' from 'transformers'". I solved this using [this github issue](https://github.com/huggingface/transformers/issues/36954). Basically, went to `.venv/lib/python3.12/site-packages/autodistill_florence_2/model.py`, removed `AdamW` from the transformers import and added `from torch.optim import AdamW`
3. Then, I got the error "'Florence2ForConditionalGeneration' object has no attribute '_supports_sdpa'". I solved this thanks to [this github issue](https://github.com/microsoft/OmniParser/issues/323), and forced the transformers version to 4.49.0.

Then, everything worked just fine :)

## Thoughts

Even though GroundedSAM2 is the latest model of GroundedSAM, it is not quite "automatic" yet. The resulting labels are not perfect and require some manual handling before making it into a model fine-tuning.