# -*- coding: utf-8 -*-
"""
Simulateur et Analyseur Unifié d'Antennes (Dipôle & LPDA) par Théorème des Images (4nec2)
Avec Zoom molette, Panoramique (Clic Droit), Lignes Repères, Onglet d'Analyse des Moyennes et Correctif Gain Théorique.
"""

import os
import re
import math
import subprocess
import numpy as np
import concurrent.futures
import time
import threading
import datetime
import tkinter as tk
from tkinter import ttk, messagebox

# Pour l'affichage matplotlib intégré
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import mplcursors # Optionnel : pip install mplcursors

# ----------------------------------------------------------------------
# CONFIGURATION GLOBALE
# ----------------------------------------------------------------------
NEC2_EXE = r"C:\4nec2\exe\nec2dxs1k5.exe"
WORKDIR = r"C:\4nec2\balayage"
TIMEOUT_SIMULATION = 1500

os.makedirs(WORKDIR, exist_ok=True)

# ----------------------------------------------------------------------
# CONSTANTES DE LA LPDA
# ----------------------------------------------------------------------
TAG_BASE = 9000
NB_ELEM = 8
NSEG_ELEM = [15, 15, 17, 19, 21, 25, 31, 31]
NSEG_REPLI = 5
TL_CROISEE = True

LPDA_DEFAUT = dict(
    l_elem_mm=[75.0, 94.5, 119.0, 150.0, 189.0, 238.0, 250.0, 250.0],
    s_elem_mm=[27.0, 34.0, 42.5, 53.5, 67.5, 85.0, 107.0],
    repli_mm=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0, 64.0],
    k_l=0.8,
    k_s=0.7,
    zc_boom=70.0,
    rayon_mm=0.5,
    f_ref=500.0,
)

# ----------------------------------------------------------------------
# UTILITAIRES COMMUNS
# ----------------------------------------------------------------------
def obtenir_prochain_nom_fichier(dossier, nom_base="resultat", extension=".npz"):
    index = 1
    nom_base = nom_base.replace(".npz", "")
    while True:
        nom_fichier = f"{nom_base}{index}{extension}"
        chemin_complet = os.path.join(dossier, nom_fichier)
        if not os.path.exists(chemin_complet):
            return chemin_complet
        index += 1

def _n(v, nd=6):
    s = f"{v:.{nd}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s

# ----------------------------------------------------------------------
# GÉOMÉTRIE & GÉNÉRATION NEC
# ----------------------------------------------------------------------
def _tag_elem(i):
    return TAG_BASE + i + 1

def _tag_repli(i, cote):
    return TAG_BASE + 10 * (i + 1) + cote

def _seg_centre(nseg):
    return (nseg + 1) // 2

def _geometrie_lpda(params):
    k_l, k_s = params['k_l'], params['k_s']
    L, S, R = params['l_elem'], params['s_elem'], params['repli']
    x = [0.0]
    for s in S:
        x.append(x[-1] + s * k_s)
    l_eff = [(L[i] + 2.0 * R[i]) * k_l for i in range(NB_ELEM)]
    fils = []
    for i in range(NB_ELEM):
        demi = 0.5 * L[i] * k_l
        fils.append((_tag_elem(i), NSEG_ELEM[i], (x[i], 0.0, +demi), (x[i], 0.0, -demi)))
        if R[i] > 0:
            d = R[i] * k_l
            fils.append((_tag_repli(i, 1), NSEG_REPLI, (x[i], 0.0, +demi), (x[i] - d, 0.0, +demi)))
            fils.append((_tag_repli(i, 2), NSEG_REPLI, (x[i], 0.0, -demi), (x[i] - d, 0.0, -demi)))
    z0 = -params['zc_boom'] if TL_CROISEE else params['zc_boom']
    tls = []
    for i in range(NB_ELEM - 1):
        tls.append((_tag_elem(i), _seg_centre(NSEG_ELEM[i]), _tag_elem(i + 1), _seg_centre(NSEG_ELEM[i + 1]), z0, S[i] * k_s))
    return dict(fils=fils, tls=tls, feed=(_tag_elem(0), _seg_centre(NSEG_ELEM[0])), x_elem=x, l_eff=l_eff)

def calculer_decalage_centre_phase(f_values, params):
    if params['type_antenne'] == "Dipole":
        return np.zeros_like(f_values)
    geo = _geometrie_lpda(params)
    f_res = 300.0 / (2.0 * np.array(geo['l_eff']))
    x_centre = np.interp(f_values, f_res[::-1], np.array(geo['x_elem'])[::-1])
    return x_centre - params.get('ref_h', 0.0)

def _orienter(p, alpha_deg, zs):
    x, y, z = p
    x1, y1, z1 = -z, y, x
    a = math.radians(alpha_deg)
    ca, sa = math.cos(a), math.sin(a)
    return (x1 * ca - y1 * sa, x1 * sa + y1 * ca, z1 + zs)

def _cartes_antenne_lpda(params, orienter):
    geo = _geometrie_lpda(params)
    gw = ""
    for tag, nseg, p1, p2 in geo['fils']:
        q1, q2 = orienter(p1), orienter(p2)
        gw += f"GW {tag} {nseg} {_n(q1[0])} {_n(q1[1])} {_n(q1[2])} {_n(q2[0])} {_n(q2[1])} {_n(q2[2])} {_n(params['radius'], 8)}\n"
    tl = "".join([f"TL {t1} {s1} {t2} {s2} {z0:.4f} {lg:.6f} 0 0 0 0\n" for t1, s1, t2, s2, z0, lg in geo['tls']])
    ex = f"EX 0 {geo['feed'][0]} {geo['feed'][1]} 0 1.0 0 0\n"
    return gw, tl, ex

def _cartes_antenne_dipole(params, h, alpha):
    L = (300.0 / params['F0']) * params['l_coeff']
    z1, z2 = -0.5 * L, 0.5 * L
    gw = f"GW 9000 21 0 0 {z1:.6f} 0 0 {z2:.6f} {params['radius']:.6f}\n"
    gm = f"GM 0 0 {alpha:.4f} 0 0 0 0 {h:.6f} 0\n"
    ex = "EX 0 9000 11 0 1.0 0 0\n"
    return gw + gm, "", ex

def _generer_fichier_nec(h, f_min, n_freq, f_pas, alpha, mode_sol, params, chemin_nec):
    if params['type_antenne'] == "Dipole":
        antenne_str, tl_str, ex_str = _cartes_antenne_dipole(params, h, alpha)
        theta_gain = 0.0
    else:
        zs = h - params.get('ref_h', 0.0)
        antenne_str, tl_str, ex_str = _cartes_antenne_lpda(params, lambda p: _orienter(p, alpha, zs))
        theta_gain = 0.0 if mode_sol == "Parfait" else 180.0

    mesh_str, gn_str, ge_val = "", "GN -1\n", "0"
    if mode_sol == "Grille":
        X, Y, Nx, Ny = params['taille_plaque'], params['taille_plaque'], params['n_mailles'], params['n_mailles']
        r_x, r_y = Y / (2 * math.pi * 1000 * Nx), X / (2 * math.pi * 1000 * Ny)
        mesh_str = (
            f"GW 1 {Ny} {_n(-0.5*(X/1000))} {_n(-0.5*(Y/1000))} 0 {_n(-0.5*(X/1000))} {_n(0.5*(Y/1000))} 0 {_n(r_x, 8)}\n"
            f"GM 1 {Nx} 0 0 0 {_n(X/(1000*Nx))} 0 0 1\n"
            f"GW {Nx+2} {Nx} {_n(-0.5*(X/1000))} {_n(-0.5*(Y/1000))} 0 {_n(0.5*(X/1000))} {_n(-0.5*(Y/1000))} 0 {_n(r_y, 8)}\n"
            f"GM 1 {Ny} 0 0 0 0 {_n(Y/(1000*Ny))} 0 {Nx+2}\n"
        )
    elif mode_sol == "Parfait":
        gn_str, ge_val = "GN 1\n", "1"

    contenu = (
        f"CM Simulation {params['type_antenne']}\nCE\n"
        f"{antenne_str}{mesh_str}GE {ge_val}\n"
        f"LD 5 0 0 0 58000000\n{gn_str}EK\n{ex_str}{tl_str}"
        f"FR 0 {n_freq} 0 0 {f_min:.4f} {f_pas:.4f}\n"
        f"RP 0 1 1 1000 {theta_gain:.1f} 0 0 0\nEN\n"
    )
    with open(chemin_nec, "w") as fobj:
        fobj.write(contenu)

# ----------------------------------------------------------------------
# EXECUTION ET EXTRACTION
# ----------------------------------------------------------------------
def _executer_nec2(chemin_nec, chemin_out):
    if os.path.exists(chemin_out):
        os.remove(chemin_out)
    proc = subprocess.run([NEC2_EXE], input=f"{chemin_nec}\n{chemin_out}\n\n\n\n\n", text=True, cwd=WORKDIR, capture_output=True, timeout=TIMEOUT_SIMULATION)
    if not os.path.exists(chemin_out):
        raise RuntimeError(f"Echec NEC2 : {proc.stderr}")

def _extraire_impedances(chemin_out, n_freq):
    impedances = []
    in_params = False
    with open(chemin_out, "r", errors="ignore") as fobj:
        for ligne in fobj:
            if "- - - ANTENNA INPUT PARAMETERS - - -" in ligne:
                in_params = True
            elif in_params and ("CURRENTS AND LOCATION" in ligne or "POWER BUDGET" in ligne):
                in_params = False
            elif in_params:
                valeurs = re.findall(r'[-+]?\d\.\d+E[+-]\d{2}', ligne)
                if len(valeurs) >= 6:
                    impedances.append(complex(float(valeurs[4]), float(valeurs[5])))
    return impedances[:n_freq]

def _extraire_gain_isole(chemin_out, n_freq):
    gains = []
    in_rp = False
    with open(chemin_out, "r", errors="ignore") as fobj:
        for ligne in fobj:
            if "- - - RADIATION PATTERNS - - -" in ligne:
                in_rp = True
            elif in_rp:
                parts = ligne.strip().split()
                if len(parts) >= 5:
                    try:
                        gains.append(float(parts[4]))
                        in_rp = False
                    except ValueError:
                        pass
    while len(gains) < n_freq:
        gains.append(np.nan)
    return np.array(gains[:n_freq])

# ----------------------------------------------------------------------
# MOTEURS MULTITHREADÉS UNIFIÉS
# ----------------------------------------------------------------------
def _decouper_frequences(f_min, f_pas, n_freq, nb_blocs):
    if n_freq <= 1 or nb_blocs <= 1:
        return [(0, f_min, n_freq)]
    blocs = []
    for idx_arr in np.array_split(np.arange(n_freq), min(n_freq, nb_blocs)):
        if len(idx_arr) > 0:
            blocs.append((int(idx_arr[0]), f_min + int(idx_arr[0]) * f_pas, len(idx_arr)))
    return blocs

def executer_simulation_phase(f_min, f_pas, n_freq, h_values, alpha_values, params, progress_cb, phase="isolee"):
    mode_sol = "isolee" if phase == "isolee" else params['sol_type']
    n_alpha, k_nbr = len(alpha_values), len(h_values)
    
    Z0_re = 72.0 if params['type_antenne'] == "Dipole" else 50.0
    if params['type_antenne'] == "Dipole" and mode_sol == "Grille":
        Z0_re = 85.0
    Z0 = Z0_re + 0j

    Gamma_all = np.full((n_alpha, k_nbr, n_freq), np.nan, dtype=complex)
    G_iso_all = np.zeros((n_alpha, n_freq)) if phase == "isolee" else None

    nb_workers = os.cpu_count() or 4
    blocs_f = _decouper_frequences(f_min, f_pas, n_freq, max(1, (nb_workers * 2) // (n_alpha * k_nbr))) if phase != "isolee" else _decouper_frequences(f_min, f_pas, n_freq, max(1, nb_workers // n_alpha))

    tasks = [(ia, alpha, ih, h, ib, i_start, f_start, nf_bloc)
             for ia, alpha in enumerate(alpha_values)
             for ih, h in enumerate(h_values)
             for ib, (i_start, f_start, nf_bloc) in enumerate(blocs_f)]

    def worker(ia, alpha, ih, h, ib, i_start, f_start, nf_bloc):
        nom = f"sim_{phase}_a{ia}_h{ih}_b{ib}"
        chemin_nec, chemin_out = os.path.join(WORKDIR, nom + ".nec"), os.path.join(WORKDIR, nom + ".out")
        try:
            _generer_fichier_nec(h if phase != "isolee" else 10.0, f_start, nf_bloc, f_pas, alpha, mode_sol, params, chemin_nec)
            _executer_nec2(chemin_nec, chemin_out)
            return ia, ih, i_start, nf_bloc, _extraire_impedances(chemin_out, nf_bloc), _extraire_gain_isole(chemin_out, nf_bloc) if phase == "isolee" else None, None
        except Exception as exc:
            return ia, ih, i_start, nf_bloc, None, None, exc

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=nb_workers) as executor:
        for future in concurrent.futures.as_completed({executor.submit(worker, *t): t for t in tasks}):
            ia, ih, i_start, nf_bloc, impedances, gains, err = future.result()
            if not err and impedances:
                for j, Z in enumerate(impedances):
                    Gamma_all[ia, ih, i_start + j] = (Z - Z0) / (Z + Z0)
                if phase == "isolee":
                    G_iso_all[ia, i_start:i_start + nf_bloc] = gains
            completed += 1
            progress_cb(completed, len(tasks))
            
    return Gamma_all, G_iso_all

def calculer_gain(Gamma_complex, Gamma_iso, f_values, h_values, params):
    Gamma_iso_b = Gamma_iso[:, np.newaxis, :]
    Gamma_reflechi = Gamma_complex - Gamma_iso_b
    S_reflechi_dB = 20.0 * np.log10(np.abs(Gamma_reflechi) + 1e-15)
    Mismatch = 20.0 * np.log10(1.0 - np.abs(Gamma_iso_b)**2 + 1e-15)

    H_brut = h_values.reshape(1, -1, 1)
    Fm = f_values.reshape(1, 1, -1)
    
    delta_z = calculer_decalage_centre_phase(f_values, params).reshape(1, 1, -1)
    H_eff = H_brut + delta_z if params.get('corr_centre_phase', False) else H_brut
    
    Att_eff = -21.55 + 20.0 * np.log10(H_eff) + 20.0 * np.log10(Fm)
    G = (S_reflechi_dB + Att_eff - Mismatch) / 2.0
    return G, np.squeeze(H_eff)

def _normaliser_gain_3d(G, n_a, n_k, n_f):
    """Garantit que G a exactement la forme (n_a, n_k, n_f)."""
    G = np.asarray(G)
    if G.shape == (n_a, n_k, n_f):
        return G
    if G.size == n_a * n_k * n_f:
        return G.reshape(n_a, n_k, n_f)
    # Secours si dimensions permutées ou tronquées dans un ancien fichier
    G_3d = np.atleast_3d(G)
    return G_3d
# ----------------------------------------------------------------------
# INTERFACE GRAPHIQUE UNIFIÉE
# ----------------------------------------------------------------------
class AppUnifiee(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simulateur & Analyseur Unifié d'Antennes (4nec2)")
        self.geometry("1200x850")
        self.configure(padx=10, pady=10)

        # Variables Simulation
        self.var_antenne = tk.StringVar(value="Dipole")
        self.var_mode = tk.StringVar(value="Fréquence")
        self.var_sol = tk.StringVar(value="Parfait")
        self.var_corr_cp = tk.BooleanVar(value=True)

        self.var_f0 = tk.DoubleVar(value=435.0)
        self.var_lcoeff = tk.DoubleVar(value=0.475)
        self.var_rayon = tk.DoubleVar(value=0.5)

        self.var_fmin = tk.DoubleVar(value=400.0)
        self.var_fmax = tk.DoubleVar(value=500.0)
        self.var_fpas = tk.DoubleVar(value=5.0)
        self.var_ffixe = tk.DoubleVar(value=435.0)

        self.var_kmin = tk.DoubleVar(value=0.5)
        self.var_kmax = tk.DoubleVar(value=3.0)
        self.var_kpoints = tk.IntVar(value=51)
        self.var_kfixe = tk.DoubleVar(value=1.0)

        self.var_alpha_min = tk.DoubleVar(value=90.0)
        self.var_alpha_max = tk.DoubleVar(value=90.0)
        self.var_alpha_pas = tk.DoubleVar(value=10.0)

        self.var_plaque = tk.DoubleVar(value=5000.0)
        self.var_mailles = tk.IntVar(value=50)
        self.var_fichier = tk.StringVar(value="mesure")
        
        # Variables Visu & Moyenne
        self.var_gain_theo = tk.BooleanVar(value=False)
        self.lignes_v = []
        self._last_antenne = "Dipole"
        
        d = LPDA_DEFAUT
        self.lpda_l = [tk.DoubleVar(value=v) for v in d['l_elem_mm']]
        self.lpda_s = [tk.DoubleVar(value=v) for v in d['s_elem_mm']]
        self.lpda_r = [tk.DoubleVar(value=v) for v in d['repli_mm']]

        self.colors_list = plt.cm.tab10.colors

        self.creer_widgets()
        self.maj_ui()

    def _champ(self, parent, row, texte, var, col=0):
        ttk.Label(parent, text=texte).grid(row=row, column=col, padx=5, pady=3, sticky="e")
        ent = ttk.Entry(parent, textvariable=var, width=10)
        ent.grid(row=row, column=col+1, padx=5, pady=3, sticky="w")
        return ent

    def creer_widgets(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # ================= ONGLET 1 : SIMULATION =================
        self.tab_simu = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_simu, text="1. Paramétrage & Simulation")

        pan_gauche = ttk.Frame(self.tab_simu)
        pan_gauche.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        fr_ant = ttk.LabelFrame(pan_gauche, text="Choix de l'Antenne")
        fr_ant.pack(fill=tk.X, pady=5)
        ttk.Radiobutton(fr_ant, text="Dipôle Simple", variable=self.var_antenne, value="Dipole", command=self.maj_ui).grid(row=0, column=0, padx=10, pady=5)
        ttk.Radiobutton(fr_ant, text="LPDA (8 Éléments)", variable=self.var_antenne, value="LPDA", command=self.maj_ui).grid(row=0, column=1, padx=10, pady=5)

        self.fr_params_ant = ttk.Frame(fr_ant)
        self.fr_params_ant.grid(row=1, column=0, columnspan=2, sticky="we", pady=5)
        self._champ(self.fr_params_ant, 0, "F0 Design (MHz):", self.var_f0)
        self.lbl_lcoeff = ttk.Label(self.fr_params_ant, text="Coeff Longueur (L=x*λ):")
        self.lbl_lcoeff.grid(row=0, column=2, sticky="e", padx=5)
        self.ent_lcoeff = ttk.Entry(self.fr_params_ant, textvariable=self.var_lcoeff, width=8)
        self.ent_lcoeff.grid(row=0, column=3, sticky="w")
        self._champ(self.fr_params_ant, 1, "Rayon fil (mm):", self.var_rayon)
        
        self.fr_lpda_adv = ttk.LabelFrame(fr_ant, text="Paramètres Avancés LPDA")
        self.chk_cp = ttk.Checkbutton(self.fr_lpda_adv, text="Corriger Centre de Phase", variable=self.var_corr_cp)
        self.chk_cp.pack(anchor="w", padx=5, pady=2)

        fr_sol = ttk.LabelFrame(pan_gauche, text="Type de Réflecteur")
        fr_sol.pack(fill=tk.X, pady=5)
        ttk.Radiobutton(fr_sol, text="Sol Parfait (Infini)", variable=self.var_sol, value="Parfait", command=self.maj_ui).grid(row=0, column=0, padx=5, pady=5)
        ttk.Radiobutton(fr_sol, text="Grille Maillée", variable=self.var_sol, value="Grille", command=self.maj_ui).grid(row=0, column=1, padx=5, pady=5)
        self.fr_grille = ttk.Frame(fr_sol)
        self.fr_grille.grid(row=1, column=0, columnspan=2, pady=5)
        self._champ(self.fr_grille, 0, "Taille plaque (mm):", self.var_plaque)
        self._champ(self.fr_grille, 0, "Nb Mailles (NxN):", self.var_mailles, col=2)

        pan_droit = ttk.Frame(self.tab_simu)
        pan_droit.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        fr_mode = ttk.LabelFrame(pan_droit, text="Mode de Balayage")
        fr_mode.pack(fill=tk.X, pady=5)
        ttk.Radiobutton(fr_mode, text="Fréquence", variable=self.var_mode, value="Fréquence", command=self.maj_ui).pack(side=tk.LEFT, padx=10, pady=5)
        ttk.Radiobutton(fr_mode, text="Hauteur", variable=self.var_mode, value="Hauteur", command=self.maj_ui).pack(side=tk.LEFT, padx=10, pady=5)

        self.fr_plages = ttk.Frame(pan_droit)
        self.fr_plages.pack(fill=tk.X, pady=5)
        
        f1 = ttk.LabelFrame(self.fr_plages, text="Fréquence (MHz)")
        f1.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        self.ent_fmin = self._champ(f1, 0, "F Min:", self.var_fmin)
        self.ent_fmax = self._champ(f1, 1, "F Max:", self.var_fmax)
        self.ent_fpas = self._champ(f1, 2, "Pas:", self.var_fpas)
        self.ent_ffixe = self._champ(f1, 3, "F Fixe:", self.var_ffixe)

        f2 = ttk.LabelFrame(self.fr_plages, text="Hauteur (K * λ)")
        f2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        self.ent_kmin = self._champ(f2, 0, "K Min:", self.var_kmin)
        self.ent_kmax = self._champ(f2, 1, "K Max:", self.var_kmax)
        self.ent_kpts = self._champ(f2, 2, "Nb Pts:", self.var_kpoints)
        self.ent_kfixe = self._champ(f2, 3, "K Fixe:", self.var_kfixe)

        f3 = ttk.LabelFrame(pan_droit, text="Angles Alpha (°)")
        f3.pack(fill=tk.X, pady=5)
        self._champ(f3, 0, "Min:", self.var_alpha_min)
        self._champ(f3, 0, "Max:", self.var_alpha_max, col=2)
        self._champ(f3, 0, "Pas:", self.var_alpha_pas, col=4)

        fr_run = ttk.LabelFrame(pan_droit, text="Lancement")
        fr_run.pack(fill=tk.X, pady=10)
        self._champ(fr_run, 0, "Nom fichier de sortie :", self.var_fichier)
        self.lbl_status = ttk.Label(fr_run, text="Prêt.", foreground="blue", font=("Segoe UI", 10, "bold"))
        self.lbl_status.grid(row=1, column=0, columnspan=4, pady=8)
        self.progress_bar = ttk.Progressbar(fr_run, orient="horizontal", mode="determinate")
        self.progress_bar.grid(row=2, column=0, columnspan=4, sticky="we", padx=10, pady=5)
        self.btn_run = ttk.Button(fr_run, text="Lancer la Simulation", command=self.lancer_simulation)
        self.btn_run.grid(row=3, column=0, columnspan=4, sticky="we", ipady=10, pady=5, padx=10)

        # ================= ONGLET 2 : VISUALISATION =================
        self.tab_visu = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_visu, text="2. Visualisation des Résultats")

        visu_gauche = ttk.Frame(self.tab_visu, width=300)
        visu_gauche.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        visu_droite = ttk.Frame(self.tab_visu)
        visu_droite.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        fr_listes = ttk.Frame(visu_gauche)
        fr_listes.pack(fill=tk.BOTH, expand=True)

        ttk.Label(fr_listes, text="1. Fichiers (sélectionnez-en):").pack(anchor="w")
        self.lst_fichiers = tk.Listbox(fr_listes, selectmode=tk.MULTIPLE, exportselection=False, height=10)
        self.lst_fichiers.pack(fill=tk.X, expand=False, pady=(0, 10))
        self.lst_fichiers.bind("<<ListboxSelect>>", self.maj_liste_courbes)

        ttk.Label(fr_listes, text="2. Courbes disponibles (Sélectionnez):").pack(anchor="w")
        scroll_c = ttk.Scrollbar(fr_listes)
        scroll_c.pack(side=tk.RIGHT, fill=tk.Y)
        self.lst_courbes = tk.Listbox(fr_listes, selectmode=tk.MULTIPLE, exportselection=False, yscrollcommand=scroll_c.set)
        self.lst_courbes.pack(fill=tk.BOTH, expand=True)
        scroll_c.config(command=self.lst_courbes.yview)

        fr_btns = ttk.Frame(visu_gauche)
        fr_btns.pack(fill=tk.X, pady=5)
        ttk.Button(fr_btns, text="Rafraîchir Fichiers", command=self.actualiser_liste).pack(fill=tk.X, pady=2)
        ttk.Button(fr_btns, text="Tracer Courbes Sélectionnées", command=self.tracer_graphique).pack(fill=tk.X, pady=2)
        ttk.Checkbutton(fr_btns, text="Afficher Gain Théorique (Espace Libre)", variable=self.var_gain_theo).pack(anchor="w", pady=5)

        # Lignes verticales (Repères)
        fr_lignes = ttk.LabelFrame(visu_gauche, text="Repères (Lignes Verticales)")
        fr_lignes.pack(fill=tk.X, pady=5)
        ttk.Label(fr_lignes, text="Val. X :").pack(side=tk.LEFT, padx=2)
        self.ent_ligne_v = ttk.Entry(fr_lignes, width=6)
        self.ent_ligne_v.pack(side=tk.LEFT, padx=2, pady=5)
        ttk.Button(fr_lignes, text="Ajouter", command=self.ajouter_ligne_v).pack(side=tk.LEFT, padx=2)
        ttk.Button(fr_lignes, text="Effacer", command=self.effacer_lignes_v).pack(side=tk.LEFT, padx=2)

        # Cible
        fr_cible = ttk.Frame(visu_gauche)
        fr_cible.pack(fill=tk.X, pady=5)
        ttk.Label(fr_cible, text="Axe X :").grid(row=0, column=0, sticky="w")
        self.var_axex = tk.StringVar(value="Fréquence")
        ttk.Combobox(fr_cible, textvariable=self.var_axex, values=["Fréquence", "Hauteur"], state="readonly", width=10).grid(row=0, column=1)
        ttk.Label(fr_cible, text="Valeur cible :").grid(row=1, column=0, sticky="w", pady=5)
        self.ent_cible = ttk.Entry(fr_cible, width=12)
        self.ent_cible.insert(0, "1.0")
        self.ent_cible.grid(row=1, column=1, pady=5)

        # Matplotlib Intégré
        self.fig, self.ax = plt.subplots(figsize=(7, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=visu_droite)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        toolbar = NavigationToolbar2Tk(self.canvas, visu_droite)
        toolbar.update()
        ttk.Label(visu_droite, text="💡 Molette = Zoom | Clic Droit + Glisser = Déplacer (Panoramique)", foreground="gray").pack(anchor="e")

        # Evénements pour Zoom (molette) et Pan (clic droit)
        self.canvas.mpl_connect('scroll_event', self.zoom_molette)
        self.canvas.mpl_connect('button_press_event', self.on_press_pan)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion_pan)
        self.canvas.mpl_connect('button_release_event', self.on_release_pan)

        # ================= ONGLET 3 : ANALYSE & MOYENNE =================
        self.tab_moy = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_moy, text="3. Analyse & Moyenne")

        moy_gauche = ttk.Frame(self.tab_moy)
        moy_gauche.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        fr_moy_f = ttk.LabelFrame(moy_gauche, text="1. Sélection du fichier")
        fr_moy_f.pack(fill=tk.X, pady=5)
        self.combo_fichier_moy = ttk.Combobox(fr_moy_f, state="readonly", width=40)
        self.combo_fichier_moy.pack(padx=5, pady=5)

        fr_moy_p = ttk.LabelFrame(moy_gauche, text="2. Paramètres de la Plage")
        fr_moy_p.pack(fill=tk.X, pady=5)
        
        ttk.Label(fr_moy_p, text="Axe d'analyse :").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.var_moy_axe = tk.StringVar(value="Fréquence")
        ttk.Combobox(fr_moy_p, textvariable=self.var_moy_axe, values=["Fréquence", "Hauteur"], state="readonly", width=12).grid(row=0, column=1, sticky="w", padx=5)

        self.var_moy_cible = tk.DoubleVar(value=1.0)
        ttk.Label(fr_moy_p, text="Valeur cible (autre axe) :").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        ttk.Entry(fr_moy_p, textvariable=self.var_moy_cible, width=10).grid(row=1, column=1, sticky="w", padx=5)

        self.var_moy_min = tk.DoubleVar(value=400.0)
        self.var_moy_max = tk.DoubleVar(value=500.0)
        ttk.Label(fr_moy_p, text="Plage X Min :").grid(row=2, column=0, padx=5, pady=5, sticky="e")
        ttk.Entry(fr_moy_p, textvariable=self.var_moy_min, width=10).grid(row=2, column=1, sticky="w", padx=5)
        ttk.Label(fr_moy_p, text="Plage X Max :").grid(row=3, column=0, padx=5, pady=5, sticky="e")
        ttk.Entry(fr_moy_p, textvariable=self.var_moy_max, width=10).grid(row=3, column=1, sticky="w", padx=5)

        ttk.Button(moy_gauche, text="Calculer la Moyenne", command=self.calculer_moyenne).pack(fill=tk.X, pady=10)

        fr_moy_res = ttk.LabelFrame(self.tab_moy, text="Résultats (Comparaison avec Espace Libre)")
        fr_moy_res.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.txt_moy_res = tk.Text(fr_moy_res, font=("Consolas", 10))
        self.txt_moy_res.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Initialisation Listes
        self.map_fichiers = {}
        self.map_courbes = {}
        self.actualiser_liste()

    def maj_ui(self):
        etat_grille = "normal" if self.var_sol.get() == "Grille" else "disabled"
        for w in self.fr_grille.winfo_children():
            w.configure(state=etat_grille)
        
        # Ne réinitialiser les fréquences par défaut que si le type d'antenne change réellement
        ant_actuelle = self.var_antenne.get()
        if getattr(self, "_last_antenne", None) != ant_actuelle:
            self._last_antenne = ant_actuelle
            if ant_actuelle == "Dipole":
                self.var_f0.set(435.0)
                self.var_fmin.set(400.0)
                self.var_fmax.set(500.0)
            else:
                self.var_f0.set(500.0)
                self.var_fmin.set(500.0)
                self.var_fmax.set(2000.0)

        if ant_actuelle == "Dipole":
            self.lbl_lcoeff.grid()
            self.ent_lcoeff.grid()
            self.fr_lpda_adv.grid_remove()
        else:
            self.lbl_lcoeff.grid_remove()
            self.ent_lcoeff.grid_remove()
            self.fr_lpda_adv.grid(row=2, column=0, columnspan=2, sticky="we", pady=5)

        if self.var_mode.get() == "Fréquence":
            self.ent_ffixe.configure(state="disabled")
            self.ent_fmin.configure(state="normal")
            self.ent_fmax.configure(state="normal")
            self.ent_fpas.configure(state="normal")
            self.ent_kfixe.configure(state="normal")
            self.ent_kmin.configure(state="disabled")
            self.ent_kmax.configure(state="disabled")
            self.ent_kpts.configure(state="disabled")
            self.var_axex.set("Fréquence")
        else:
            self.ent_ffixe.configure(state="normal")
            self.ent_fmin.configure(state="disabled")
            self.ent_fmax.configure(state="disabled")
            self.ent_fpas.configure(state="disabled")
            self.ent_kfixe.configure(state="disabled")
            self.ent_kmin.configure(state="normal")
            self.ent_kmax.configure(state="normal")
            self.ent_kpts.configure(state="normal")
            self.var_axex.set("Hauteur")

    # ================= LOGIQUE SIMULATION =================
    def lancer_simulation(self):
        params = {
            'type_antenne': self.var_antenne.get(), 'sol_type': self.var_sol.get(),
            'F0': self.var_f0.get(), 'radius': self.var_rayon.get() / 1000.0,
            'taille_plaque': self.var_plaque.get(), 'n_mailles': self.var_mailles.get(),
            'corr_centre_phase': self.var_corr_cp.get(),
            'l_coeff': self.var_lcoeff.get(),
            'k_l': LPDA_DEFAUT['k_l'], 'k_s': LPDA_DEFAUT['k_s'], 'zc_boom': LPDA_DEFAUT['zc_boom'],
            'l_elem': [v.get() / 1000.0 for v in self.lpda_l],
            's_elem': [v.get() / 1000.0 for v in self.lpda_s],
            'repli': [v.get() / 1000.0 for v in self.lpda_r],
            'ref_h': 0.0
        }

        if self.var_mode.get() == "Hauteur":
            f_min, f_pas, n_freq = self.var_ffixe.get(), 0.0, 1
            k_values = np.linspace(self.var_kmin.get(), self.var_kmax.get(), self.var_kpoints.get())
        else:
            f_min, f_pas = self.var_fmin.get(), self.var_fpas.get()
            n_freq = max(1, int(round((self.var_fmax.get() - f_min) / f_pas)) + 1)
            k_values = np.array([self.var_kfixe.get()])

        f_values = f_min + np.arange(n_freq) * f_pas
        h_values = k_values * (300.0 / params['F0'])
        
        a_min, a_max, a_pas = self.var_alpha_min.get(), self.var_alpha_max.get(), self.var_alpha_pas.get()
        alpha_values = a_min + np.arange(1 if a_max == a_min else int(round((a_max - a_min) / a_pas)) + 1) * a_pas

        self.btn_run.configure(state="disabled")
        threading.Thread(target=self._thread_simu, args=(f_min, f_pas, n_freq, f_values, k_values, h_values, alpha_values, params), daemon=True).start()

    def _thread_simu(self, f_min, f_pas, n_freq, f_values, k_values, h_values, alpha_values, params):
        try:
            def format_duree(sec):
                h, r = divmod(int(sec), 3600)
                m, s = divmod(r, 60)
                if h > 0:
                    return f"{h}h {m:02d}m {s:02d}s"
                return f"{m:02d}m {s:02d}s"

            def make_cb(nom_etape):
                t_etape = time.time()
                def cb(val, tot):
                    elapsed = time.time() - t_etape
                    if val > 0:
                        eta = (elapsed / val) * (tot - val)
                        eta_str = format_duree(eta)
                    else:
                        eta_str = "calcul..."
                    pct = (val / tot) * 100 if tot > 0 else 0
                    msg = f"⏳ {nom_etape} - {val}/{tot} ({pct:.1f}%) | Écoulé: {format_duree(elapsed)} | Restant approx: {eta_str}"
                    self.after(0, lambda v=val, m=msg, t=tot: update_ui(v, t, m))
                
                def update_ui(val, tot, msg):
                    self.lbl_status.config(text=msg)
                    self.progress_bar.config(value=val, maximum=tot)
                return cb

            t0 = time.time()
            
            cb_iso = make_cb("Étape 1/2 (Espace Libre)")
            Gamma_iso, G_iso = executer_simulation_phase(f_min, f_pas, n_freq, np.array([10.0]), alpha_values, params, cb_iso, phase="isolee")
            
            cb_sol = make_cb(f"Étape 2/2 (Balayage {params['sol_type']})")
            Gamma_complex, _ = executer_simulation_phase(f_min, f_pas, n_freq, h_values, alpha_values, params, cb_sol, phase="sol")

            self.after(0, lambda: self.lbl_status.config(text="Calcul du gain et sauvegarde..."))
            G, _ = calculer_gain(Gamma_complex, Gamma_iso, f_values, h_values, params)

            nom_out = self.var_fichier.get().strip() or f"mesure_{params['type_antenne']}"
            if not nom_out.endswith(".npz"):
                nom_out += ".npz"
            f_out = obtenir_prochain_nom_fichier(WORKDIR, nom_out, "")
            
            np.savez(f_out, f=f_values, h=h_values, k=k_values, alpha=alpha_values, 
                     G=G, G_iso=G_iso, antenne=params['type_antenne'], mode=params['sol_type'])

            self.after(0, lambda: self.lbl_status.config(text=f"✅ Terminé ({format_duree(time.time()-t0)}). Fichier : {os.path.basename(f_out)}"))
            self.after(0, self.actualiser_liste)
        except Exception as e:
            self.after(0, lambda: self.lbl_status.config(text=f"❌ Erreur : {e}"))
        finally:
            self.after(0, lambda: self.btn_run.config(state="normal"))

    # ================= LOGIQUE D'INTERACTION GRAPHIQUE =================
    def zoom_molette(self, event):
        if event.inaxes != self.ax:
            return
        base_scale = 1.1
        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()

        if event.button == 'up':
            scale_factor = 1 / base_scale
        elif event.button == 'down':
            scale_factor = base_scale
        else:
            return

        new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_height = (cur_ylim[1] - cur_ylim[0]) * scale_factor
        relx = (cur_xlim[1] - event.xdata) / (cur_xlim[1] - cur_xlim[0])
        rely = (cur_ylim[1] - event.ydata) / (cur_ylim[1] - cur_ylim[0])

        self.ax.set_xlim([event.xdata - new_width * (1 - relx), event.xdata + new_width * relx])
        self.ax.set_ylim([event.ydata - new_height * (1 - rely), event.ydata + new_height * rely])
        self.canvas.draw_idle()

    def on_press_pan(self, event):
        if event.button == 3: # Clic Droit
            self._panning = True
            self._pan_start_x = event.x
            self._pan_start_y = event.y
            self._pan_start_xlim = self.ax.get_xlim()
            self._pan_start_ylim = self.ax.get_ylim()

    def on_motion_pan(self, event):
        if getattr(self, '_panning', False) and event.inaxes == self.ax:
            dx = event.x - self._pan_start_x
            dy = event.y - self._pan_start_y
            
            bbox = self.ax.bbox
            x_scale = (self._pan_start_xlim[1] - self._pan_start_xlim[0]) / bbox.width
            y_scale = (self._pan_start_ylim[1] - self._pan_start_ylim[0]) / bbox.height
            
            self.ax.set_xlim(self._pan_start_xlim[0] - dx * x_scale, self._pan_start_xlim[1] - dx * x_scale)
            self.ax.set_ylim(self._pan_start_ylim[0] - dy * y_scale, self._pan_start_ylim[1] - dy * y_scale)
            self.canvas.draw_idle()

    def on_release_pan(self, event):
        if event.button == 3:
            self._panning = False

    def ajouter_ligne_v(self):
        try:
            val = float(self.ent_ligne_v.get())
            self.lignes_v.append(val)
            self.tracer_graphique()
        except ValueError:
            pass

    def effacer_lignes_v(self):
        self.lignes_v.clear()
        self.tracer_graphique()

    # ================= LOGIQUE VISUALISATION & MOYENNE =================
    def actualiser_liste(self):
        self.lst_fichiers.delete(0, tk.END)
        self.lst_courbes.delete(0, tk.END)
        self.map_fichiers.clear()
        
        fichiers = [f for f in os.listdir(WORKDIR) if f.endswith('.npz')]
        fichiers_tries = sorted(fichiers, key=lambda x: os.path.getmtime(os.path.join(WORKDIR, x)), reverse=True)
        
        display_list = []
        for f in fichiers_tries:
            date_str = datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(WORKDIR, f))).strftime('%d/%m %H:%M')
            disp = f"[{date_str}] {f}"
            self.map_fichiers[disp] = f
            self.lst_fichiers.insert(tk.END, disp)
            display_list.append(disp)
        
        self.combo_fichier_moy['values'] = display_list
        if display_list:
            self.combo_fichier_moy.current(0)

    def maj_liste_courbes(self, event=None):
        sels = self.lst_fichiers.curselection()
        self.lst_courbes.delete(0, tk.END)
        self.map_courbes.clear()
        
        modes_detectes = set()
        for i in sels:
            nom_f = self.map_fichiers[self.lst_fichiers.get(i)]
            try:
                data = np.load(os.path.join(WORKDIR, nom_f))
                nom_court = nom_f.replace('.npz', '')
                f_arr, k_arr = np.atleast_1d(data['f']), np.atleast_1d(data['k'])
                
                # Détection automatique du mode de balayage du fichier
                if len(k_arr) > 1 and len(f_arr) == 1:
                    modes_detectes.add("Hauteur")
                elif len(f_arr) > 1 and len(k_arr) == 1:
                    modes_detectes.add("Fréquence")

                for ia, a in enumerate(np.atleast_1d(data['alpha'])):
                    disp_c = f"{nom_court} (α={a}°)"
                    self.lst_courbes.insert(tk.END, disp_c)
                    self.map_courbes[disp_c] = (nom_f, ia, a)
            except Exception:
                pass

        # Ajuste automatiquement l'Axe X si les fichiers sélectionnés ont un axe de balayage explicite
        if len(modes_detectes) == 1:
            self.var_axex.set(modes_detectes.pop())

    def tracer_graphique(self):
        sels_c = self.lst_courbes.curselection()
        if not sels_c:
            return

        self.ax.clear()
        axe_x_defaut = self.var_axex.get()
        try:
            cible = float(self.ent_cible.get() or "1.0")
        except ValueError:
            cible = 1.0
        afficher_theo = self.var_gain_theo.get()
        color_idx = 0
        label_x = axe_x_defaut
        
        for i in sels_c:
            disp_c = self.lst_courbes.get(i)
            nom_f, ia, alpha = self.map_courbes[disp_c]
            nom_court = nom_f.replace(".npz", "")
            
            data = np.load(os.path.join(WORKDIR, nom_f))
            f_arr = np.atleast_1d(data['f']).ravel()
            k_arr = np.atleast_1d(data['k']).ravel()
            a_arr = np.atleast_1d(data['alpha']).ravel()
            
            G = _normaliser_gain_3d(data['G'], len(a_arr), len(k_arr), len(f_arr))
            ia = min(ia, G.shape[0] - 1)

            # Adaptation automatique si le fichier est un balayage 1D explicite
            axe_x = axe_x_defaut
            if len(k_arr) > 1 and len(f_arr) == 1:
                axe_x = "Hauteur"
            elif len(f_arr) > 1 and len(k_arr) == 1:
                axe_x = "Fréquence"

            if axe_x == "Hauteur":
                idx_c = min(int(np.argmin(np.abs(f_arr - cible))), G.shape[2] - 1)
                y_data = np.ravel(G[ia, :, idx_c])
                x_data = np.ravel(k_arr)
                label_x = f"Hauteur k (F cible={f_arr[idx_c]:.0f}MHz)"
            else:
                idx_c = min(int(np.argmin(np.abs(k_arr - cible))), G.shape[1] - 1)
                y_data = np.ravel(G[ia, idx_c, :])
                x_data = np.ravel(f_arr)
                label_x = f"Fréquence MHz (k cible={k_arr[idx_c]:.2f})"

            # Sécurité absolue sur les dimensions de x_data et y_data
            n_pts = min(len(x_data), len(y_data))
            x_data = x_data[:n_pts]
            y_data = y_data[:n_pts]

            if n_pts == 0 or np.all(np.isnan(y_data)):
                continue
            
            c = self.colors_list[color_idx % len(self.colors_list)]
            self.ax.plot(x_data, y_data, label=f"{nom_court} (α={alpha}°)", color=c, marker='.' if n_pts < 50 else None)
            
            if afficher_theo and 'G_iso' in data:
                try:
                    g_iso = np.asarray(data['G_iso'])
                    if g_iso.ndim == 3:
                        g_iso = g_iso[:, 0, :]
                    elif g_iso.ndim == 1:
                        g_iso = g_iso.reshape(1, -1)
                    
                    ia_iso = min(ia, g_iso.shape[0] - 1)
                    if axe_x == "Hauteur":
                        idx_f_iso = min(idx_c, g_iso.shape[1] - 1)
                        self.ax.axhline(float(g_iso[ia_iso, idx_f_iso]), color=c, linestyle='--', alpha=0.7)
                    else:
                        y_iso = np.ravel(g_iso[ia_iso, :])
                        n_iso = min(len(x_data), len(y_iso))
                        self.ax.plot(x_data[:n_iso], y_iso[:n_iso], color=c, linestyle='--', alpha=0.7)
                except Exception:
                    pass

            color_idx += 1

        for val_x in self.lignes_v:
            self.ax.axvline(x=val_x, color='black', linestyle='-', linewidth=1.5, alpha=0.8)

        self.ax.set_xlabel(label_x)
        self.ax.set_ylabel("Gain (dB)")
        self.ax.grid(True, linestyle='-', alpha=0.3)
        if color_idx > 0:
            self.ax.legend(loc="upper right", fontsize=8)
        self.fig.tight_layout()
        
        try:
            mplcursors.cursor(self.ax, hover=True).connect("add", lambda sel: sel.annotation.set_text(f"{sel.target[0]:.2f}, {sel.target[1]:.2f} dB"))
        except NameError:
            pass

        self.canvas.draw_idle()
    
    def calculer_moyenne(self):
        nom_disp = self.combo_fichier_moy.get()
        if not nom_disp:
            return
        nom_f = self.map_fichiers.get(nom_disp)
        
        try:
            data = np.load(os.path.join(WORKDIR, nom_f))
            f_arr = np.atleast_1d(data['f']).ravel()
            k_arr = np.atleast_1d(data['k']).ravel()
            a_arr = np.atleast_1d(data['alpha']).ravel()
            G = _normaliser_gain_3d(data['G'], len(a_arr), len(k_arr), len(f_arr))
            g_iso_data = data['G_iso'] if 'G_iso' in data else None
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur de lecture:\n{e}")
            return

        axe = self.var_moy_axe.get()
        # Adaptation automatique si le fichier ne comporte qu'un point sur l'axe choisi
        if len(k_arr) > 1 and len(f_arr) == 1:
            axe = "Hauteur"
            self.var_moy_axe.set("Hauteur")
        elif len(f_arr) > 1 and len(k_arr) == 1:
            axe = "Fréquence"
            self.var_moy_axe.set("Fréquence")

        cible = self.var_moy_cible.get()
        vmin, vmax = self.var_moy_min.get(), self.var_moy_max.get()
        
        self.txt_moy_res.delete("1.0", tk.END)
        self.txt_moy_res.insert(tk.END, f"Analyse du fichier: {nom_f}\n")
        
        if axe == "Fréquence":
            idx_c = min(int(np.argmin(np.abs(k_arr - cible))), G.shape[1] - 1)
            masque = (f_arr >= vmin) & (f_arr <= vmax)
            self.txt_moy_res.insert(tk.END, f"Cible fixée : k = {k_arr[idx_c]:.2f} | Plage : {vmin} à {vmax} MHz\n")
            self.txt_moy_res.insert(tk.END, "-"*65 + "\n")
            
            for ia, alpha in enumerate(a_arr):
                G_coupe = np.ravel(G[ia, idx_c, masque])
                if len(G_coupe) == 0 or np.all(np.isnan(G_coupe)):
                    continue
                
                mean_db = 10 * np.log10(np.nanmean(10 ** (G_coupe / 10.0)))
                
                texte_comp = ""
                if g_iso_data is not None:
                    try:
                        g_iso = g_iso_data
                        if g_iso.ndim == 3:
                            g_iso = g_iso[:, 0, :]
                        if g_iso.ndim == 1:
                            g_iso = np.atleast_2d(g_iso)
                        
                        iso_coupe = g_iso[ia, masque]
                        if len(iso_coupe) > 0 and not np.all(np.isnan(iso_coupe)):
                            iso_mean_db = 10 * np.log10(np.nanmean(10 ** (iso_coupe / 10.0)))
                            delta = mean_db - iso_mean_db
                            texte_comp = f" | Théo: {iso_mean_db:.2f} dB (Δ = {delta:+.2f} dB)"
                    except Exception:
                        pass
                
                self.txt_moy_res.insert(tk.END, f"➤ Angle α = {alpha}° : Moyenne = {mean_db:.2f} dB{texte_comp}\n")
        
        else: # Axe = Hauteur
            idx_c = min(int(np.argmin(np.abs(f_arr - cible))), G.shape[2] - 1)
            masque = (k_arr >= vmin) & (k_arr <= vmax)
            self.txt_moy_res.insert(tk.END, f"Cible fixée : F = {f_arr[idx_c]:.0f} MHz | Plage : {vmin} à {vmax} k\n")
            self.txt_moy_res.insert(tk.END, "-"*65 + "\n")
            
            for ia, alpha in enumerate(a_arr):
                G_coupe = np.ravel(G[ia, masque, idx_c])
                if len(G_coupe) == 0 or np.all(np.isnan(G_coupe)):
                    continue
                
                mean_db = 10 * np.log10(np.nanmean(10 ** (G_coupe / 10.0)))
                
                texte_comp = ""
                if g_iso_data is not None:
                    try:
                        g_iso = g_iso_data
                        if g_iso.ndim == 3:
                            g_iso = g_iso[:, 0, :]
                        if g_iso.ndim == 1:
                            g_iso = np.atleast_2d(g_iso)
                        
                        iso_val = g_iso[ia, min(idx_c, g_iso.shape[1] - 1)]
                        if not np.isnan(iso_val):
                            delta = mean_db - iso_val
                            texte_comp = f" | Théo: {iso_val:.2f} dB (Δ = {delta:+.2f} dB)"
                    except Exception:
                        pass

                self.txt_moy_res.insert(tk.END, f"➤ Angle α = {alpha}° : Moyenne = {mean_db:.2f} dB{texte_comp}\n")

if __name__ == "__main__":
    app = AppUnifiee()
    app.mainloop()