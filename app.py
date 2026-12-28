# ============================================================
# NEXUS CRYPTO v8.0 — Backend Flask COMPLET
# Prêt pour Render.com (gère le PORT automatiquement)
# ============================================================
import os
from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
from PIL import Image
import scipy.stats as stat
import io as BytesIO
import base64
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor

app = Flask(__name__)

# ============================================================
# ALGORITHME
# ============================================================
def vectoriser_image(image):
    N, M, _ = image.shape
    return (image[:,:,0].reshape(1,N*M), image[:,:,1].reshape(1,N*M),
            image[:,:,2].reshape(1,N*M), N, M)

def tent_map(x0, r, N):
    u = np.zeros(N); u[0] = x0
    for i in range(1, N):
        u[i] = r*u[i-1] if u[i-1] < 0.5 else r*(1-u[i-1])
    return u

def generer_vecteurs_chaotiques(x0, r, NM):
    u = tent_map(x0, r, 2*NM)
    K = (np.floor(u[:NM]*1e14) % 256).astype(np.uint8)
    L = (np.floor(u[NM:]*1e14) % 256).astype(np.uint8)
    C = (K % 2).astype(np.uint8)
    return u, K, L, C

def generer_permutation(V): return np.argsort(V[:256]).astype(np.uint8)
def generer_sbox(P): return P.reshape(16, 16)

def calculer_IV(R, G, B):
    NM = R.shape[1]; s = 0
    for i in range(NM):
        s += (int(R[0,i]) ^ int(G[0,i]) ^ int(B[0,i]))
    return s % 256

def substitution_vecteur(V, K, C, SB1, SB2):
    NM = V.shape[1]; Vc = np.zeros(NM, dtype=np.uint8); prev = 0
    for i in range(NM):
        x = int(V[0,i]) ^ prev
        r_ = x >> 4; l_ = x & 0x0F
        y = (int(SB1[r_,l_]) if C[i]==0 else int(SB2[r_,l_])) ^ int(K[i])
        Vc[i] = y; prev = y
    return Vc.reshape(1, NM)

def chiffrer_image(image, x0=0.3, r=1.99):
    if image.shape[2] == 4: image = image[:,:,:3]
    image = image.copy()
    R, G, B, N, M = vectoriser_image(image)
    NM = N*M
    u, K, L, C = generer_vecteurs_chaotiques(x0, r, NM)
    SB1 = generer_sbox(generer_permutation(K))
    SB2 = generer_sbox(generer_permutation(L))
    IV = calculer_IV(R, G, B)
    R[0,0] ^= IV; G[0,0] ^= IV; B[0,0] ^= IV
    Rc = substitution_vecteur(R, K, C, SB1, SB2)
    Gc = substitution_vecteur(G, K, C, SB1, SB2)
    Bc = substitution_vecteur(B, K, C, SB1, SB2)
    Ic = np.stack((Rc.reshape(N,M), Gc.reshape(N,M), Bc.reshape(N,M)), axis=-1)
    return Ic.astype(np.uint8), (x0, r, IV), SB1, SB2

def inverse_sbox(SB):
    Sinv = np.zeros((16,16), dtype=np.uint8)
    for i in range(16):
        for j in range(16):
            Sinv[SB[i,j]//16, SB[i,j]%16] = i*16 + j
    return Sinv

def dechiffrer_vecteur(Vc, K, C, SB1inv, SB2inv):
    NM = Vc.shape[1]; V = np.zeros(NM, dtype=np.uint8); prev = 0
    for i in range(NM):
        y = int(Vc[0,i]); s_val = y ^ int(K[i])
        x = int(SB1inv[s_val//16, s_val%16]) if C[i]==0 else int(SB2inv[s_val//16, s_val%16])
        V[i] = x ^ prev; prev = y
    return V.reshape(1, NM)

def dechiffrer_image(Ic, params):
    x0, r, IV = params
    Rc, Gc, Bc, N, M = vectoriser_image(Ic)
    NM = N*M
    u, K, L, C = generer_vecteurs_chaotiques(x0, r, NM)
    SB1inv = inverse_sbox(generer_sbox(generer_permutation(K)))
    SB2inv = inverse_sbox(generer_sbox(generer_permutation(L)))
    R = dechiffrer_vecteur(Rc, K, C, SB1inv, SB2inv)
    G = dechiffrer_vecteur(Gc, K, C, SB1inv, SB2inv)
    B = dechiffrer_vecteur(Bc, K, C, SB1inv, SB2inv)
    R[0,0] ^= IV; G[0,0] ^= IV; B[0,0] ^= IV
    I = np.stack((R.reshape(N,M), G.reshape(N,M), B.reshape(N,M)), axis=-1)
    return I.astype(np.uint8)

# ============================================================
# ANALYSE
# ============================================================
def image_entropy(V):
    counts = np.unique(V, return_counts=True)[1]
    p = counts / counts.sum()
    return float(stat.entropy(p, base=2))

def correlation(img, d='h'):
    if d=='h': X,Y = img[:,:-1].flatten(), img[:,1:].flatten()
    elif d=='v': X,Y = img[:-1,:].flatten(), img[1:,:].flatten()
    else: X,Y = img[:-1,:-1].flatten(), img[1:,1:].flatten()
    return float(np.corrcoef(X, Y)[0,1])

def NPCR(i1, i2):
    d = i1 != i2; return float(np.sum(d)/d.size*100)

def UACI(i1, i2):
    d = np.abs(i1.astype(np.int16)-i2.astype(np.int16))
    return float(np.sum(d)/(255*d.size)*100)

def to_b64_pil(img):
    buf = BytesIO.BytesIO()
    Image.fromarray(img).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()

def fig_to_b64(fig):
    buf = BytesIO.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100, facecolor='#0a0a0f')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

# ============================================================
# GRAPHIQUES
# ============================================================
def plot_histogrammes(img, Ic):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), facecolor='#0a0a0f')
    for c, (col, clr) in enumerate(zip(['R','G','B'], ['#ef4444','#22c55e','#3b82f6'])):
        axes[0,c].hist(img[:,:,c].flatten(), bins=256, color=clr, alpha=0.85)
        axes[0,c].set_title(f'Originale — {col}', color='#fbbf24', fontweight='bold')
        axes[0,c].set_facecolor('#12121a'); axes[0,c].tick_params(colors='#8b8b9e')
        axes[1,c].hist(Ic[:,:,c].flatten(), bins=256, color=clr, alpha=0.85)
        axes[1,c].set_title(f'Chiffrée — {col}', color='#fbbf24', fontweight='bold')
        axes[1,c].set_facecolor('#12121a'); axes[1,c].tick_params(colors='#8b8b9e')
    plt.tight_layout()
    return fig_to_b64(fig)

def plot_correlation(img, Ic):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), facecolor='#0a0a0f')
    for c, (col, clr) in enumerate(zip(['R','G','B'], ['#ef4444','#22c55e','#3b82f6'])):
        X = img[:,:-1,c].flatten(); Y = img[:,1:,c].flatten()
        axes[0,c].scatter(X[::100], Y[::100], s=2, alpha=0.4, color=clr)
        axes[0,c].set_title(f'Originale — {col} (h)', color='#fbbf24', fontweight='bold')
        axes[0,c].set_facecolor('#12121a'); axes[0,c].tick_params(colors='#8b8b9e')
        X = Ic[:,:-1,c].flatten(); Y = Ic[:,1:,c].flatten()
        axes[1,c].scatter(X[::100], Y[::100], s=2, alpha=0.4, color=clr)
        axes[1,c].set_title(f'Chiffrée — {col} (h)', color='#fbbf24', fontweight='bold')
        axes[1,c].set_facecolor('#12121a'); axes[1,c].tick_params(colors='#8b8b9e')
    plt.tight_layout()
    return fig_to_b64(fig)

def plot_sboxes(SB1, SB2):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='#0a0a0f')
    im1 = axes[0].imshow(SB1, cmap='viridis'); axes[0].set_title('SB1 (16×16)', color='#fbbf24', fontweight='bold')
    axes[0].tick_params(colors='#8b8b9e')
    plt.colorbar(im1, ax=axes[0], fraction=0.046)
    im2 = axes[1].imshow(SB2, cmap='viridis'); axes[1].set_title('SB2 (16×16)', color='#fbbf24', fontweight='bold')
    axes[1].tick_params(colors='#8b8b9e')
    plt.colorbar(im2, ax=axes[1], fraction=0.046)
    plt.tight_layout()
    return fig_to_b64(fig)

def plot_npcr(npcr, uaci):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0a0a0f')
    labels = ['NPCR', 'UACI']
    obtained = [npcr, uaci]
    theoretical = [99.6094, 33.4635]
    x = np.arange(len(labels)); width = 0.35
    b1 = ax.bar(x - width/2, obtained, width, label='Obtenu', color='#6366f1')
    b2 = ax.bar(x + width/2, theoretical, width, label='Théorique', color='#fbbf24')
    for bar in b1: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f'{bar.get_height():.2f}%', ha='center', color='#fff', fontweight='bold')
    for bar in b2: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f'{bar.get_height():.2f}%', ha='center', color='#fcd34d', fontweight='bold')
    ax.set_ylabel('Pourcentage (%)', color='#8b8b9e')
    ax.set_title('Attaque différentielle — NPCR & UACI', color='#fbbf24', fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels, color='#fff')
    ax.tick_params(colors='#8b8b9e')
    ax.legend(facecolor='#12121a', edgecolor='#333', labelcolor='#fff')
    ax.set_facecolor('#12121a')
    for s in ax.spines.values(): s.set_color('#333')
    ax.set_ylim(0, 110)
    plt.tight_layout()
    return fig_to_b64(fig)

# ============================================================
# ROUTES
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chiffrer', methods=['POST'])
def chiffrer():
    try:
        start = time.time()
        f = request.files['image']
        im = Image.open(f).convert('RGB')
        image = np.array(im)
        x0 = float(request.form.get('x0', 0.3))
        r = float(request.form.get('r', 1.99))
        
        Ic, params, SB1, SB2 = chiffrer_image(image, x0, r)
        Id = dechiffrer_image(Ic, params)
        
        identical = bool(np.array_equal(image, Id))
        diff_max = int(np.max(np.abs(image.astype(int) - Id.astype(int))))
        
        ent_o = [image_entropy(image[:,:,c]) for c in range(3)]
        ent_c = [image_entropy(Ic[:,:,c]) for c in range(3)]
        
        corr_o, corr_c = {}, {}
        for c in range(3):
            for d in ['h','v','d']:
                corr_o[f"{c}_{d}"] = correlation(image[:,:,c], d)
                corr_c[f"{c}_{d}"] = correlation(Ic[:,:,c], d)
        
        im2 = image.copy(); im2[-1,-1,0] ^= 1
        Ic2, _, _, _ = chiffrer_image(im2, x0, r)
        npcr = NPCR(Ic, Ic2)
        uaci = UACI(Ic, Ic2)
        
        hist_img = plot_histogrammes(image, Ic)
        corr_img = plot_correlation(image, Ic)
        sboxes_img = plot_sboxes(SB1, SB2)
        npcr_img = plot_npcr(npcr, uaci)
        
        elapsed = time.time() - start
        
        return jsonify({
            'ok': True,
            'original': to_b64_pil(image),
            'chiffree': to_b64_pil(Ic),
            'dechiffree': to_b64_pil(Id),
            'identical': identical,
            'diff_max': diff_max,
            'entropie_orig': [round(x, 4) for x in ent_o],
            'entropie_chiffr': [round(x, 4) for x in ent_c],
            'corr_orig': {k: round(v, 4) for k, v in corr_o.items()},
            'corr_chiffr': {k: round(v, 4) for k, v in corr_c.items()},
            'npcr': round(npcr, 4),
            'uaci': round(uaci, 4),
            'IV': params[2],
            'shape': list(image.shape),
            'hist_img': hist_img,
            'corr_img': corr_img,
            'sboxes_img': sboxes_img,
            'npcr_img': npcr_img,
            'elapsed': round(elapsed, 2),
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 400

@app.route('/export_pdf', methods=['POST'])
def export_pdf():
    try:
        f = request.files['image']
        im = Image.open(f).convert('RGB')
        image = np.array(im)
        x0 = float(request.form.get('x0', 0.3))
        r = float(request.form.get('r', 1.99))
        
        Ic, params, SB1, SB2 = chiffrer_image(image, x0, r)
        Id = dechiffrer_image(Ic, params)
        
        ent_o = [image_entropy(image[:,:,c]) for c in range(3)]
        ent_c = [image_entropy(Ic[:,:,c]) for c in range(3)]
        
        im2 = image.copy(); im2[-1,-1,0] ^= 1
        Ic2, _, _, _ = chiffrer_image(im2, x0, r)
        npcr = NPCR(Ic, Ic2)
        uaci = UACI(Ic, Ic2)
        
        buf = BytesIO.BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        width, height = A4
        
        c.setFillColor(HexColor('#6366f1'))
        c.setFont("Helvetica-Bold", 22)
        c.drawString(50, height-60, "Rapport — Chiffrement d'images")
        
        c.setFillColor(HexColor('#1a1a1a'))
        c.setFont("Helvetica", 12)
        c.drawString(50, height-90, f"Paramètres : x0 = {x0}, r = {r}")
        
        y_img = height - 250
        for i, (img, label) in enumerate([(image, "Originale"), (Ic, "Chiffrée"), (Id, "Déchiffrée")]):
            img_pil = Image.fromarray(img)
            img_buf = BytesIO.BytesIO()
            img_pil.save(img_buf, format='PNG')
            img_buf.seek(0)
            c.drawImage(ImageReader(img_buf), 50 + i*180, y_img, width=160, height=160)
            c.setFont("Helvetica-Bold", 10)
            c.drawString(50 + i*180, y_img - 15, label)
        
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, height-300, "Analyse statistique")
        
        c.setFont("Helvetica", 11)
        c.drawString(50, height-330, f"Entropie originale : R={ent_o[0]:.3f}  G={ent_o[1]:.3f}  B={ent_o[2]:.3f}")
        c.drawString(50, height-350, f"Entropie chiffrée  : R={ent_c[0]:.3f}  G={ent_c[1]:.3f}  B={ent_c[2]:.3f}")
        c.drawString(50, height-370, f"NPCR : {npcr:.2f}%  (théorique 99.61%)")
        c.drawString(50, height-390, f"UACI : {uaci:.2f}%  (théorique 33.46%)")
        c.drawString(50, height-410, f"Déchiffrement exact : {'OUI' if np.array_equal(image, Id) else 'NON'}")
        
        c.showPage()
        c.save()
        buf.seek(0)
        
        return send_file(buf, mimetype='application/pdf',
                         as_attachment=True, download_name='rapport_chiffrement.pdf')
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 400

@app.route('/comparer', methods=['POST'])
def comparer():
    try:
        files = request.files.getlist('images')
        x0 = float(request.form.get('x0', 0.3))
        r = float(request.form.get('r', 1.99))
        
        results = []
        for f in files:
            im = Image.open(f).convert('RGB')
            image = np.array(im)
            Ic, params, SB1, SB2 = chiffrer_image(image, x0, r)
            Id = dechiffrer_image(Ic, params)
            ent_c = [image_entropy(Ic[:,:,c]) for c in range(3)]
            im2 = image.copy(); im2[-1,-1,0] ^= 1
            Ic2, _, _, _ = chiffrer_image(im2, x0, r)
            results.append({
                'name': f.filename,
                'ent_c': [round(x, 3) for x in ent_c],
                'npcr': round(NPCR(Ic, Ic2), 2),
                'uaci': round(UACI(Ic, Ic2), 2),
                'identical': bool(np.array_equal(image, Id))
            })
        return jsonify({'ok': True, 'results': results})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 400

# ============================================================
# LANCEMENT (compatible local + Render)
# ============================================================
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)

