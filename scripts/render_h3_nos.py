import os
import sys
import glob
import re
import math
import subprocess
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("CRITICAL: Pillow is required. Run 'pip install pillow'")
    sys.exit(1)

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent
CUBES_DIR = PROJECT_ROOT / "data" / "cubes"
IMAGES_DIR = PROJECT_ROOT / "data" / "images" / "h3_natural_orbitals"
os.makedirs(IMAGES_DIR, exist_ok=True)

LOCAL_VMD_PATH = "/Applications/VMD 1.9.4a57-arm64-Rev12.app/Contents/MacOS/startup.command"
VMD_EXE = LOCAL_VMD_PATH if os.path.exists(LOCAL_VMD_PATH) else os.environ.get("VMD_EXE", "vmd")

VMD_TEMPLATE = """
display projection Orthographic
display depthcue off
display rendermode GLSL
color Display Background white
axes location off
display resize 500 500

material change ambient   EdgyShiny 0.31
material change diffuse   EdgyShiny 0.72
material change shininess EdgyShiny 1.00
material change opacity   EdgyShiny 0.85 

mol new "{CUBE_PATH}" type cube first 0 last -1 step 1 filebonds 0 autobonds 0 waitfor all

mol modstyle 0 0 VDW 0.25 32.0
mol modmaterial 0 0 Opaque
color Element H gray

draw color silver
draw cylinder {{0.0 {Y_TOP} 0.0}} {{{NEG_X_BOT} {NEG_Y_BOT} 0.0}} radius 0.02
draw cylinder {{{NEG_X_BOT} {NEG_Y_BOT} 0.0}} {{{X_BOT} {NEG_Y_BOT} 0.0}} radius 0.02
draw cylinder {{{X_BOT} {NEG_Y_BOT} 0.0}} {{0.0 {Y_TOP} 0.0}} radius 0.02

mol addrep 0
mol modstyle 1 0 Isosurface {ISO} 0 0 0 1 1
mol modcolor 1 0 ColorID 0 
mol modmaterial 1 0 EdgyShiny

mol addrep 0
mol modstyle 2 0 Isosurface -{ISO} 0 0 0 1 1
mol modcolor 2 0 ColorID 4
mol modmaterial 2 0 EdgyShiny

display resetview
rotate x by 20
scale by {CAM_SCALE}
display update
after 200
render TachyonInternal "{OUTPUT_TGA}"
quit
"""

def main():
    cube_files = glob.glob(str(CUBES_DIR / "h3_p*_R*_occ*.cube"))
    cube_files.sort()
    
    for cube_path in cube_files:
        filename = os.path.basename(cube_path)
        png_path = str(IMAGES_DIR / filename.replace('.cube', '.png'))
        
        match = re.search(r'_p(\d+)_R(\d+\.\d+)_occ(\d+\.\d+)\.cube', filename)
        if not match:
            continue
            
        p_idx = int(match.group(1))
        r_val = float(match.group(2))
        occ_val = float(match.group(3))
        
        if r_val <= 1.0:
            current_iso = 0.24 if p_idx == 1 else 0.18
            cam_scale = 0.55  
        else:
            current_iso = 0.08
            cam_scale = 0.80  
        
        y_top = r_val / math.sqrt(3)
        x_bot = r_val / 2.0
        y_bot = r_val / (2.0 * math.sqrt(3))
        
        output_tga = png_path.replace('.png', '.tga')
        temp_vmd = png_path.replace('.png', '_temp.vmd')

        script_content = VMD_TEMPLATE.format(
            CUBE_PATH=cube_path, OUTPUT_TGA=output_tga, ISO=current_iso,
            CAM_SCALE=cam_scale,
            Y_TOP=y_top, X_BOT=x_bot, NEG_X_BOT=-x_bot, 
            Y_BOT=y_bot, NEG_Y_BOT=-y_bot
        )

        with open(temp_vmd, "w") as f: 
            f.write(script_content)
            
        subprocess.run([VMD_EXE, "-dispdev", "text", "-e", temp_vmd], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        
        # Post-Processing: Convert to PNG and add Occupation HUD
        if os.path.exists(output_tga):
            with Image.open(output_tga) as img:
                draw = ImageDraw.Draw(img)
                
                # Load EB Garamond font at a larger size
                try:
                    font = ImageFont.truetype("EBGaramond-Regular.ttf", 46)
                except IOError:
                    try:
                        font = ImageFont.truetype("EBGaramond.ttf", 46)
                    except IOError:
                        font = ImageFont.load_default()
                
                # Raw value formatting
                hud_text = f"{occ_val:.4f}"
                
                if hasattr(draw, 'textbbox'):
                    bbox = draw.textbbox((0, 0), hud_text, font=font)
                    text_w = bbox[2] - bbox[0]
                    text_h = bbox[3] - bbox[1]
                else:
                    text_w, text_h = draw.textsize(hud_text, font=font)
                
                img_w, img_h = img.size
                
                # Bottom-Center Anchor
                x_pos = (img_w - text_w) // 2
                y_pos = img_h - text_h - 30 
                
                outline_color = "white"
                for adj_x in [-2, -1, 1, 2]:
                    for adj_y in [-2, -1, 1, 2]:
                        draw.text((x_pos + adj_x, y_pos + adj_y), hud_text, font=font, fill=outline_color)
                        
                draw.text((x_pos, y_pos), hud_text, font=font, fill="black")
                
                img.save(png_path, "PNG")
            os.remove(output_tga)
            
        if os.path.exists(temp_vmd): 
            os.remove(temp_vmd)
            
        print(f"Rendered: {os.path.basename(png_path)} (Iso: {current_iso}, Scale: {cam_scale})")

if __name__ == "__main__":
    main()