import argparse
import os
import time
import random
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from data_loader import ImageDataset
from effects import process_batch
from watermark import add_watermark, load_quotes
from analyzer import analyze_image

def blaze_images(args):
    """Main pipeline for batch image processing."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Blazing on {device} (RTX 3050 vibes).")
    
    if args.four_k:
        args.resize = 4096
        args.batch_size = max(1, min(args.batch_size, 4))  # VRAM-safe for 3050
        print(f"4K Mode: {args.resize}px, batch={args.batch_size}")
    else:
        args.resize = min(args.resize, 2048)  # Cap to avoid VRAM issues
        print(f"Resize: {args.resize}px, batch={args.batch_size}")
    
    if args.max_images:
        print(f"Testing: Limiting to {args.max_images} images")
    
    print(f"Effect: {args.effect}, Quality: {args.quality}")
    
    # Transform pipeline: Resize to square (no crop needed)
    transform = transforms.Compose([
        transforms.Resize(args.resize),
    ])
    mode = "Resize (square)"
    print(f"Mode: {mode}, Batch size: {args.batch_size}, Workers: {args.num_workers}")
    
    font_size = max(48, int(args.resize / 21))
    quote_lines = [args.watermark_text] if args.watermark and args.watermark_text else []
    if args.watermark and not args.watermark_text:
        quote_lines = load_quotes('cyberpunk_quotes.txt')
    
    dataset = ImageDataset(args.input_dir, transform)
    if len(dataset) == 0:
        print("No images found in input_dir. Check path or file formats (.jpg, .jpeg, .png).")
        return
    
    # Filter valid images
    valid_indices = []
    for i in range(len(dataset)):
        img, _ = dataset[i]
        if img is not None:
            valid_indices.append(i)
    
    dataset.images = [dataset.images[i] for i in valid_indices]
    if args.max_images and len(dataset) > args.max_images:
        dataset.images = dataset.images[:args.max_images]
    print(f"Loaded {len(dataset)} valid images")
    
    if len(dataset) == 0:
        print("No valid images after filtering. Exiting.")
        return
    
    # Custom collate to handle PIL Images
    def pil_collate(batch):
        valid_batch = [(img, fname) for img, fname in batch if img is not None]
        if not valid_batch:
            return None, None
        images, filenames = zip(*valid_batch)
        return list(images), list(filenames)
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=pil_collate, pin_memory=True, prefetch_factor=2)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Analysis output file
    analysis_file = os.path.join(os.path.abspath(args.output_dir), "image_analysis.txt")
    with open(analysis_file, 'w') as f:
        f.write("Image Analysis Results\n====================\n")
    
    start_time = time.time()
    processed = 0
    pbar = tqdm(total=len(dataset), desc="Blazing images")
    
    for batch_images, filenames in dataloader:
        if batch_images is None or filenames is None:
            continue
        
        # Convert PIL Images to tensors
        valid_tensors = [transforms.ToTensor()(img) for img in batch_images]
        valid_fnames = filenames
        if not valid_tensors:
            continue
        
        with torch.no_grad():
            output_batch = process_batch(valid_tensors, device, effect=args.effect, quality=args.quality)
        
        for i, (out_tensor, fname) in enumerate(zip(output_batch.cpu(), valid_fnames)):
            # Analyze original image
            stats = analyze_image(valid_tensors[i], device)
            with open(analysis_file, 'a') as f:
                f.write(f"\nImage: {fname}\n")
                f.write(f"Mean Brightness: {stats['mean_brightness']:.3f}\n")
                f.write(f"Contrast: {stats['contrast']:.3f}\n")
                f.write(f"Dominant Color (RGB): {stats['dominant_color']}\n")
                f.write(f"Edge Density: {stats['edge_density']:.3f}\n")
            
            # Save processed image
            out_img = transforms.ToPILImage()(out_tensor)
            if args.watermark and quote_lines:
                random_quote = random.choice(quote_lines) if quote_lines else args.watermark_text
                out_img = add_watermark(out_img, random_quote, font_size)
            base_name = fname.rsplit('.', 1)[0]
            out_path = os.path.join(args.output_dir, f"blazed_{base_name}.png")
            out_img.save(out_path, 'PNG', optimize=True)
            processed += 1
            pbar.update(1)
    
    pbar.close()
    elapsed = time.time() - start_time
    imgs_sec = processed / elapsed if elapsed > 0 else 0
    print(f"Blazed {processed} images in {elapsed:.2f}s ({imgs_sec:.1f} imgs/sec). Output: {args.output_dir}")
    print(f"Analysis saved to: {analysis_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Modular CUDA Image Blazer")
    parser.add_argument('--input_dir', required=True, help="Input image folder (e.g., imgset_3_square)")
    parser.add_argument('--output_dir', default='./blazed', help="Output folder")
    parser.add_argument('--resize', type=int, default=1024, help="Target size")
    parser.add_argument('--batch_size', type=int, default=64, help="GPU batch size")
    parser.add_argument('--num_workers', type=int, default=2, help="DataLoader workers")
    parser.add_argument('--four_k', action='store_true', help="4K mode: 4096px, batch=4")
    parser.add_argument('--watermark', action='store_true', help="Add watermark")
    parser.add_argument('--watermark_text', default=None, help="Custom watermark text (overrides quotes if specified)")
    parser.add_argument('--max_images', type=int, help="Max images for testing")
    parser.add_argument('--effect', choices=['neon', 'glitch'], default='neon', help="Effect to apply (neon or glitch)")
    parser.add_argument('--quality', type=float, default=1.0, help="Effect intensity (0.5 to 2.0, default 1.0)")
    parser.add_argument('--preload', action='store_true', help="Preload images to RAM for testing")
    args = parser.parse_args()
    
    if args.preload:
        print("Preloading images to RAM...")
        from PIL import Image
        from glob import glob
        [Image.open(f).load() for f in glob(os.path.join(args.input_dir, '*'))]
    
    blaze_images(args)