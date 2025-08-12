import os
import hashlib
from PIL import Image
import numpy as np
import tkinter as tk
from tkinter import filedialog

def select_input_folder():
    """Ouvre une boîte de dialogue pour sélectionner le dossier d'entrée"""
    root = tk.Tk()
    root.withdraw()  # Cache la fenêtre principale
    folder_path = filedialog.askdirectory(title="Sélectionnez le dossier contenant les images")
    return folder_path

def calculate_image_hash(image_path, hash_size=8):
    """Calcule le hash d'une image pour détecter les doublons"""
    with Image.open(image_path) as img:
        img = img.convert('L').resize((hash_size, hash_size), Image.LANCZOS)
        pixels = list(img.getdata())
        avg = sum(pixels) / len(pixels)
        bits = "".join(['1' if pixel > avg else '0' for pixel in pixels])
        hex_hash = "{0:0{1}x}".format(int(bits, 2), 16)
    return hex_hash

def is_mostly_white(image_path, white_threshold=0.9):
    """Vérifie si une image est principalement blanche"""
    with Image.open(image_path) as img:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_array = np.array(img)
        white_pixels = np.all(img_array >= 240, axis=2)
        white_ratio = np.mean(white_pixels)
        
        return white_ratio >= white_threshold

def get_folder_size(folder_path):
    """Calcule la taille totale du dossier en octets"""
    total_size = 0
    for dirpath, _, filenames in os.walk(folder_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total_size += os.path.getsize(fp)
    return total_size

def format_size(size_bytes):
    """Convertit la taille en octets en format lisible"""
    for unit in ['o', 'Ko', 'Mo', 'Go']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} To"

def clean_image_folder(folder_path, white_threshold=0.9, delete=False):
    """Nettoie un dossier d'images en supprimant les doublons et images trop blanches"""
    if not folder_path:
        print("Aucun dossier sélectionné. Opération annulée.")
        return
    
    image_hashes = set()
    removed_count = 0
    white_images_removed = 0
    initial_size = get_folder_size(folder_path)
    
    print(f"\nAnalyse du dossier: {folder_path}")
    print(f"Taille initiale du dossier: {format_size(initial_size)}")
    
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        
        if not os.path.isfile(file_path) or not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            continue
        
        try:
            if is_mostly_white(file_path, white_threshold):
                if delete:
                    file_size = os.path.getsize(file_path)
                    os.remove(file_path)
                    print(f"Supprimé (trop blanc): {filename} ({format_size(file_size)})")
                else:
                    print(f"À supprimer (trop blanc): {filename}")
                white_images_removed += 1
                continue
            
            img_hash = calculate_image_hash(file_path)
            
            if img_hash in image_hashes:
                if delete:
                    file_size = os.path.getsize(file_path)
                    os.remove(file_path)
                    print(f"Supprimé (doublon): {filename} ({format_size(file_size)})")
                else:
                    print(f"À supprimer (doublon): {filename}")
                removed_count += 1
            else:
                image_hashes.add(img_hash)
                
        except Exception as e:
            print(f"Erreur avec le fichier {filename}: {str(e)}")
    
    final_size = get_folder_size(folder_path)
    space_saved = initial_size - final_size
    
    print("\n" + "="*50)
    print("RÉSUMÉ COMPLET".center(50))
    print("="*50)
    print(f"Images analysées: {len(image_hashes) + removed_count + white_images_removed}")
    print(f"Doublons détectés: {removed_count}")
    print(f"Images trop blanches détectées: {white_images_removed}")
    print(f"Images uniques conservées: {len(image_hashes)}")
    print("\nTaille du dossier:")
    print(f"- Initiale: {format_size(initial_size)}")
    print(f"- Finale: {format_size(final_size)}")
    print(f"- Espace libéré: {format_size(space_saved)}")
    print("="*50)
    
    if not delete:
        print("\nMode test uniquement. Pour supprimer les fichiers, lancez le script avec --delete")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Nettoyage d'images: suppression des doublons et images trop blanches")
    parser.add_argument('--folder', help="Dossier contenant les images à analyser (optionnel)")
    parser.add_argument('--threshold', type=float, default=0.9,
                       help="Seuil de ratio de pixels blancs (0-1, default: 0.9)")
    parser.add_argument('--delete', action='store_true',
                       help="Supprime réellement les fichiers (sinon mode test)")
    
    args = parser.parse_args()
    
    # Si aucun dossier n'est spécifié en argument, ouvrir le sélecteur
    folder_path = args.folder if args.folder else select_input_folder()
    
    if not folder_path or not os.path.isdir(folder_path):
        print("Erreur: dossier invalide ou non sélectionné")
        exit(1)
    
    clean_image_folder(folder_path, args.threshold, args.delete)