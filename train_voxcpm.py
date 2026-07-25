import os
import sys
import glob
import torch
import argparse

# Monkeypatch safetensors to avoid mmap paging file size crash on Windows
import sys
import safetensors.torch
_original_load_file = safetensors.torch.load_file
def _patched_load_file(filename, device="cpu", **kwargs):
    if sys.platform == "win32":
        kwargs["backend"] = "pread"
    return _original_load_file(filename, device=device, **kwargs)
safetensors.torch.load_file = _patched_load_file

import subprocess
# Monkeypatch subprocess.Popen to default to utf-8 and ignore errors when text mode is used,
# preventing fatal UnicodeDecodeError on Windows cp1252 locale.
_original_Popen_init = subprocess.Popen.__init__
def _patched_Popen_init(self, *args, **kwargs):
    if kwargs.get('text') or kwargs.get('universal_newlines'):
        if 'encoding' not in kwargs:
            kwargs['encoding'] = 'utf-8'
        if 'errors' not in kwargs:
            kwargs['errors'] = 'ignore'
    _original_Popen_init(self, *args, **kwargs)
subprocess.Popen.__init__ = _patched_Popen_init

from datasets import Dataset, Audio
from voxcpm.core import VoxCPM
from voxcpm.model.voxcpm import LoRAConfig
from voxcpm.training import HFVoxCPMDataset, BatchProcessor, Accelerator
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser(description="VoxCPM2 LoRA Fine-Tuning Script")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Directory containing .wav and .txt pairs")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the fine-tuned LoRA weights (.pth)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    args = parser.parse_args()

    print(f"Scanning dataset directory: {args.dataset_dir}...")
    audio_files = glob.glob(os.path.join(args.dataset_dir, "*.wav"))
    samples = []
    
    # Load VoxCPM model with LoRAConfig to get the tokenizer
    print("Loading base model to initialize tokenizer...")
    lora_cfg = LoRAConfig(
        enable_lm=True,
        enable_dit=True,
        enable_proj=False,
        r=16,
        alpha=32,
        dropout=0.05
    )
    
    # We can use the cached HF model or download it
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, lora_config=lora_cfg)
    tokenizer = model.tts_model.text_tokenizer
    
    for audio_path in audio_files:
        base_no_ext = os.path.splitext(audio_path)[0]
        txt_path = base_no_ext + ".txt"
        if os.path.exists(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                if text:
                    # Encode text using tokenizer
                    text_ids = tokenizer(text)
                    samples.append({
                        "text_ids": text_ids,
                        "audio": {"path": audio_path},
                        "is_prompt": False
                    })
            except Exception as e:
                print(f"Error reading {txt_path}: {e}")
                
    if not samples:
        print("ERROR: No valid .wav and .txt pairs found in the dataset folder!")
        sys.exit(1)
        
    print(f"Found {len(samples)} valid training samples.")
    
    # Create HF Dataset
    dataset = Dataset.from_list(samples)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    
    # Dataloader
    accelerator = Accelerator(amp=True)
    class DummyScaler:
        def step(self, optimizer):
            optimizer.step()
        def scale(self, loss):
            return loss
        def unscale_(self, optimizer):
            return optimizer
        def update(self):
            pass
    accelerator.scaler = DummyScaler()
    import functools
    accelerator.autocast = functools.partial(torch.amp.autocast, "cuda", enabled=True, dtype=torch.bfloat16)

    torch_dataset = HFVoxCPMDataset(dataset)
    dataloader = DataLoader(
        torch_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=HFVoxCPMDataset.collate_fn
    )
    
    # Batch processor
    batch_processor = BatchProcessor(
        config=model.tts_model.config,
        audio_vae=model.tts_model.audio_vae,
        dataset_cnt=1,
        device=accelerator.device
    )
    
    # Setup parameters
    tts_model = model.tts_model.to(accelerator.device)
    for name, param in tts_model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
            
    optimizer = torch.optim.AdamW(
        [p for p in tts_model.parameters() if p.requires_grad],
        lr=args.lr
    )
    
    print("Starting LoRA fine-tuning training loop...")
    tts_model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            
            # Process batch
            packed = batch_processor(batch)
            
            # Run forward pass
            with accelerator.autocast():
                outputs = tts_model(
                    text_tokens=packed["text_tokens"],
                    text_mask=packed["text_mask"],
                    audio_feats=packed["audio_feats"],
                    audio_mask=packed["audio_mask"],
                    loss_mask=packed["loss_mask"],
                    position_ids=packed["position_ids"],
                    labels=packed["labels"]
                )
                
                loss = outputs["loss/diff"] + outputs["loss/stop"]
                
            accelerator.backward(loss)
            accelerator.step(optimizer)
            accelerator.update()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{args.epochs} | Avg Loss: {avg_loss:.4f}")
        
    print(f"Saving fine-tuned LoRA weights to: {args.output_path}...")
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    lora_state_dict = model.get_lora_state_dict()
    torch.save(lora_state_dict, args.output_path)
    print("Training finished successfully!")

if __name__ == "__main__":
    main()
