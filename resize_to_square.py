from PIL import Image
import os

def resize_to_square(input_dir, output_dir, size=1024):
    """Resize all images in input_dir to square size, padding or cropping as needed."""
    os.makedirs(output_dir, exist_ok=True)
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            try:
                with Image.open(input_path) as img:
                    # Convert to RGB if RGBA
                    img = img.convert('RGB')
                    # Get dimensions
                    width, height = img.size
                    max_dim = max(width, height)
                    
                    # Create a new square image with padding
                    new_img = Image.new('RGB', (size, size), (0, 0, 0))
                    paste_x = (size - width) // 2
                    paste_y = (size - height) // 2
                    new_img.paste(img, (paste_x, paste_y))
                    
                    # Resize to exact 1024x1024
                    new_img = new_img.resize((size, size), Image.Resampling.LANCZOS)
                    new_img.save(output_path, 'PNG', optimize=True)
                    print(f"Processed: {filename}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    input_dir = "imgset_3"
    output_dir = "imgset_3_square"
    resize_to_square(input_dir, output_dir)