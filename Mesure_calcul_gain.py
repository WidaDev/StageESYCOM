# -*- coding: utf-8 -*-
import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt

C_LUMIERE = 299792458.0  # Vitesse de la lumière dans le vide (m/s)

# ==============================================================================
# 0. DONNÉES DE RÉFÉRENCE CONSTRUCTEUR : A.H. SYSTEMS SAS-573 (26.5 - 40.0 GHz)
# ==============================================================================

SAS_573_FREQ_GHZ = np.array([
    26.5, 27.0, 27.5, 28.0, 28.5, 29.0, 29.5, 30.0, 30.5, 31.0,
    31.5, 32.0, 32.5, 33.0, 33.5, 34.0, 34.5, 35.0, 35.5, 36.0,
    36.5, 37.0, 37.5, 38.0, 38.5, 39.0, 39.5, 40.0
])

SAS_573_GAIN_DBI = np.array([
    18.91, 19.07, 19.13, 19.29, 19.44, 19.59, 19.64, 19.79, 19.93, 20.07,
    20.11, 20.25, 20.38, 20.52, 20.55, 20.68, 20.80, 20.93, 20.95, 21.07,
    21.19, 21.31, 21.33, 21.44, 21.56, 21.67, 21.68, 21.79
])


# ==============================================================================
# 1. FONCTIONS DE CALCUL PHYSIQUE, IFFT VNA (TIME-GATING S11) & FILTRAGE GAIN
# ==============================================================================

def normaliser_frequences_hz(f_values):
    """Convertit un tableau de fréquences (Hz, MHz ou GHz) en Hz."""
    f_arr = np.atleast_1d(f_values).astype(float)
    moy = np.mean(f_arr)
    if moy < 1000.0:          # Exprimé en GHz (ex: 60.0)
        return f_arr * 1e9
    elif moy < 1e7:           # Exprimé en MHz (ex: 60000.0)
        return f_arr * 1e6
    return f_arr              # Déjà en Hz


def calculer_decalage_centre_phase(f_values, params):
    """Calcule le décalage du centre de phase (en mètres) par rapport à l'ouverture."""
    f_arr = np.atleast_1d(f_values).astype(float)
    
    if not params.get('corr_centre_phase', True):
        return np.zeros_like(f_arr)
    
    if 'delta_z_cornet_m' in params and params['delta_z_cornet_m'] is not None:
        return np.full_like(f_arr, float(params['delta_z_cornet_m']))
    if 'delta_z_cornet_mm' in params and params['delta_z_cornet_mm'] is not None:
        return np.full_like(f_arr, float(params['delta_z_cornet_mm']) * 1e-3)
    
    if 'alpha_apex_deg' in params and params['alpha_apex_deg'] is not None:
        f_hz = normaliser_frequences_hz(f_arr)
        tan_alpha = np.tan(np.radians(params['alpha_apex_deg']))
        return C_LUMIERE / (4.0 * f_hz * tan_alpha)
        
    return np.full_like(f_arr, 0.048)


def filtrer_ondulations_materiel_fft(f_values_ghz, gain_dB, d_coupure_materiel_mm=25.0):
    """
    Supprime les ondulations résiduelles de cavité (ex: 2.6 GHz <-> 57.7 mm et résidus miroir)
    sans déformer les bords de bande grâce à l'extraction polynomiale d'ordre 2 et symétrie impaire.
    """
    f_ghz = np.asarray(f_values_ghz, dtype=float)
    g_dB = np.asarray(gain_dB, dtype=float)
    n_f = len(f_ghz)
    if n_f < 10:
        return g_dB.copy()

    poly_tendance = np.polyfit(f_ghz, g_dB, deg=2)
    tendance_dB = np.polyval(poly_tendance, f_ghz)
    residu_ondulation_dB = g_dB - tendance_dB

    n_pad = n_f
    res_pad = np.pad(residu_ondulation_dB, n_pad, mode='reflect', reflect_type='odd')
    n_tot = len(res_pad)
    df_hz = np.mean(np.diff(normaliser_frequences_hz(f_ghz)))

    spectre = np.fft.rfft(res_pad)
    freqs_tau = np.fft.rfftfreq(n_tot, d=df_hz)
    dist_mm = freqs_tau * (C_LUMIERE / 2.0) * 1e3

    transition_mm = max(6.0, 0.25 * d_coupure_materiel_mm)
    filtre = 0.5 * (1.0 - np.tanh((dist_mm - d_coupure_materiel_mm) / (transition_mm / 2.0)))

    res_filtre = np.fft.irfft(spectre * filtre, n=n_tot)[n_pad:n_pad + n_f]
    return tendance_dB + res_filtre


def filtrer_s11_ifft_vna_2d(Gamma_complex, f_hz, distances_mm, params,
                            d_coupure_basse_mm=25.0, demi_largeur_porte_miroir_mm=28.0,
                            egaliser_cavite_interne=True):
    """
    Time-Gating VNA exact sélectionnant UNIQUEMENT le lobe principal du pic de la plaque :
      1. Passe chaque fichier S11 dans le domaine temporel par IFFT (np.fft.ifft).
      2. Détecte le sommet exact du pic de la plaque (ex: 489.4 mm) et applique une porte
         étroite (+/- 28 mm, soit de ~461 mm à ~517 mm) qui isole uniquement le pic principal
         et supprime tous les lobes secondaires autour (à 430 mm et 545 mm).
      3. Reconvertit le pic isolé en fréquence par FFT directe pour obtenir le S11 filtré.
    """
    Gamma_2d = Gamma_complex[0, :, :].copy()  # (N_d, N_f)
    n_d, n_f = Gamma_2d.shape
    f_hz_arr = normaliser_frequences_hz(f_hz)
    f_ghz = f_hz_arr * 1e-9
    df_hz = np.mean(np.diff(f_hz_arr))

    d_arr_mm = np.atleast_1d(distances_mm).astype(float)
    h_m = d_arr_mm * 1e-3 if np.max(d_arr_mm) > 1.0 else d_arr_mm
    delta_z = calculer_decalage_centre_phase(f_hz_arr, params)
    H_eff = h_m[:, np.newaxis] + delta_z[np.newaxis, :]  # (N_d, N_f)

    # 1. Séparation initiale de Gamma_iso(f) et de l'écho du miroir
    u_fd = (f_hz_arr[np.newaxis, :] * H_eff) / C_LUMIERE
    K1 = (1.0 / (8.0 * np.pi * u_fd)) * np.exp(-1j * 4.0 * np.pi * u_fd)
    K2 = K1 ** 2

    if n_d >= 4:
        s1 = np.sqrt(np.mean(np.abs(K1) ** 2, axis=0, keepdims=True))
        s2 = np.sqrt(np.mean(np.abs(K2) ** 2, axis=0, keepdims=True))
        Ones = np.ones_like(K1)
        A_stack = np.stack([Ones.T, (K1 / s1).T, (K2 / s2).T], axis=-1) if n_d >= 6 else np.stack([Ones.T, (K1 / s1).T], axis=-1)
        Coeffs = np.matmul(np.linalg.pinv(A_stack), Gamma_2d.T[:, :, np.newaxis])[:, :, 0]
        gamma_iso_s11 = Coeffs[:, 0]
        t2_s11 = (Coeffs[:, 2] / s2[0, :]) if n_d >= 6 else np.zeros(n_f, dtype=complex)
    else:
        gamma_iso_s11 = np.mean(Gamma_2d, axis=0) if n_d > 1 else np.zeros(n_f, dtype=complex)
        t2_s11 = np.zeros(n_f, dtype=complex)

    Echo_miroir_brut = Gamma_2d - gamma_iso_s11[np.newaxis, :] - t2_s11[np.newaxis, :] * K2

    # 2. Calcul de l'IFFT VNA recalée sur la position centrale pour aligner parfaitement les pics
    n_fft = 16 * n_f
    fenetre = np.kaiser(n_f, beta=6.0)
    gain_fenetre = np.mean(fenetre)

    pas_temps_s = 1.0 / (n_fft * df_hz)
    dist_ifft_tot_mm = np.arange(n_fft) * pas_temps_s * (C_LUMIERE / 2.0) * 1e3

    d_moy_mm = np.mean(d_arr_mm)
    decalage_d_m = (d_arr_mm - d_moy_mm) * 1e-3
    recalage_phase_plaque = np.exp(+1j * 4.0 * np.pi * f_hz_arr[np.newaxis, :] * decalage_d_m[:, np.newaxis] / C_LUMIERE)

    # Courbe bleue : IFFT VNA du S11 brut complet
    S11_recale_vna = gamma_iso_s11[np.newaxis, :] + Echo_miroir_brut * recalage_phase_plaque
    ifft_s11_brut = np.fft.ifft(S11_recale_vna * fenetre[np.newaxis, :], n=n_fft, axis=1) * (n_fft / (n_f * gain_fenetre))
    spec_ifft_brut_lin = np.mean(np.abs(ifft_s11_brut), axis=0)

    # Détection du sommet exact du pic de la plaque (ex: 489.4 mm)
    zone_plaque = (dist_ifft_tot_mm >= max(120.0, d_arr_mm.min() * 0.7)) & (dist_ifft_tot_mm <= (d_arr_mm.max() + 300.0))
    if np.any(zone_plaque):
        idx_zone = np.where(zone_plaque)[0]
        L_pic_plaque_moy_mm = dist_ifft_tot_mm[idx_zone[int(np.argmax(spec_ifft_brut_lin[zone_plaque]))]]
    else:
        L_pic_plaque_moy_mm = np.mean(H_eff) * 1e3

    # 3. Porte VNA étroite (Gate Span = +/- demi_largeur_porte_miroir_mm = +/- 28 mm)
    #    Coupe net dans les premiers creux du pic (à ~462 mm et ~516 mm) sans laisser passer
    #    les oscillations secondaires à 430 mm et 535 mm !
    porte_pic_unique = np.exp(-0.5 * ((dist_ifft_tot_mm - L_pic_plaque_moy_mm) / (demi_largeur_porte_miroir_mm / 1.45)) ** 8)
    porte_pic_unique[np.abs(dist_ifft_tot_mm - L_pic_plaque_moy_mm) > (demi_largeur_porte_miroir_mm * 1.15)] = 0.0

    # Application de la porte directement sur l'IFFT complexe (sans post-modulation artificielle)
    ifft_echo_brut = np.fft.ifft((Echo_miroir_brut * recalage_phase_plaque) * fenetre[np.newaxis, :], n=n_fft, axis=1) * (n_fft / (n_f * gain_fenetre))
    ifft_echo_gate = ifft_echo_brut * porte_pic_unique[np.newaxis, :]
    spec_ifft_filtre_lin = np.mean(np.abs(ifft_echo_gate), axis=0)

    # 4. Retour en fréquence (FFT directe) et égalisation douce sans écho fantôme
    if egaliser_cavite_interne and n_f >= 10:
        amp_s11_ref = np.mean(np.abs(Echo_miroir_brut) / np.abs(K1), axis=0)
        log_amp_s11 = 20.0 * np.log10(np.maximum(amp_s11_ref, 1e-15))
        ond_s11_filtree_dB = filtrer_ondulations_materiel_fft(f_ghz, log_amp_s11, d_coupure_materiel_mm=d_coupure_basse_mm)
        correction_cavite_s11 = 10.0 ** ((ond_s11_filtree_dB - log_amp_s11) / 20.0)
        Echo_miroir_propre = Echo_miroir_brut * correction_cavite_s11[np.newaxis, :]
    else:
        Echo_miroir_propre = Echo_miroir_brut.copy()

    Gamma_filtre_complex = (gamma_iso_s11[np.newaxis, :] + Echo_miroir_propre)[np.newaxis, :, :]

    masque_aff = (dist_ifft_tot_mm >= 0.0) & (dist_ifft_tot_mm <= max(650.0, L_pic_plaque_moy_mm * 1.33))
    spec_ifft_brut_dB = 20.0 * np.log10(np.maximum(spec_ifft_brut_lin[masque_aff], 1e-7))
    spec_ifft_filtre_dB = 20.0 * np.log10(np.maximum(spec_ifft_filtre_lin[masque_aff], 1e-7))

    return (
        Gamma_filtre_complex,
        dist_ifft_tot_mm[masque_aff],
        spec_ifft_brut_dB,
        spec_ifft_filtre_dB,
        L_pic_plaque_moy_mm
    )


def estimer_gamma_iso_spatial(Gamma_complex, distances_mm, f_hz, d_min_mm=4.0):
    """
    Estime Gamma_iso fréquence par fréquence en moyennant le signal complexe
    sur un nombre entier exact de périodes spatiales lambda/2(f).
    """
    masque_d = distances_mm >= d_min_mm
    if np.sum(masque_d) < 2:
        masque_d = np.ones_like(distances_mm, dtype=bool)
        
    d_val_m = distances_mm[masque_d] * 1e-3
    gamma_val = Gamma_complex[0, masque_d, :]  # (N_d, N_freq)
    n_d, n_f = gamma_val.shape
    
    if n_d < 4:
        return np.mean(gamma_val, axis=0, keepdims=True)
        
    plage_m = d_val_m[-1] - d_val_m[0]
    pas_moyen = np.mean(np.diff(d_val_m))
    gamma_iso = np.zeros((1, n_f), dtype=complex)
    
    for i in range(n_f):
        demi_lambda_m = C_LUMIERE / (2.0 * f_hz[i])
        nb_per = int(np.floor(plage_m / demi_lambda_m))
        if nb_per >= 1:
            d_max = d_val_m[0] + nb_per * demi_lambda_m
            m_per = d_val_m <= (d_max - 0.4 * pas_moyen)
            gamma_iso[0, i] = np.mean(gamma_val[m_per, i]) if np.any(m_per) else np.mean(gamma_val[:, i])
        else:
            gamma_iso[0, i] = np.mean(gamma_val[:, i])
            
    return gamma_iso


def calculer_gain(Gamma_complex, Gamma_iso, f_values, h_values, params):
    """Calcule le gain classique (en dBi) à partir du module des coefficients de réflexion."""
    Gamma_iso_b = Gamma_iso[:, np.newaxis, :]
    Gamma_reflechi = Gamma_complex - Gamma_iso_b
    S_reflechi_dB = 20.0 * np.log10(np.abs(Gamma_reflechi) + 1e-15)
    Mismatch = 20.0 * np.log10(np.maximum(1.0 - np.abs(Gamma_iso_b)**2, 1e-15))

    h_arr = np.atleast_1d(h_values).astype(float)
    f_arr = np.atleast_1d(f_values).astype(float)
    f_hz = normaliser_frequences_hz(f_arr)
    
    if np.max(h_arr) > 1.0 and np.mean(f_hz) >= 1e9:
        h_m = h_arr * 1e-3
    else:
        h_m = h_arr
    H_brut = h_m.reshape(1, -1, 1)
    F_hz = f_hz.reshape(1, 1, -1)
    
    delta_z = calculer_decalage_centre_phase(f_hz, params).reshape(1, 1, -1)
    H_eff = H_brut + delta_z
    
    terme_propagation = (8.0 * np.pi * H_eff * F_hz) / C_LUMIERE
    Att_eff = 20.0 * np.log10(np.maximum(terme_propagation, 1e-15))
    
    G_dBi = (S_reflechi_dB + Att_eff - Mismatch) / 2.0
    H_eff_2d = np.broadcast_to(H_eff, G_dBi.shape)[0, :, :]
    return G_dBi, H_eff_2d


def calculer_gain_universel_2d(Gamma_complex, f_values_ghz, distances_mm, params,
                               d_min_mm=0.0, Gamma_iso_externe=None,
                               eliminer_double_rebond=True, d_coupure_materiel_mm=25.0):
    """
    Calcule le gain G(f, d) et G_coherent_1d(f) à partir de la matrice S11 filtrée,
    et élimine toute ondulation résiduelle issue du moyennage multi-distances.
    """
    Gamma_2d = Gamma_complex[0, :, :]  # (N_d, N_f)
    n_d, n_f = Gamma_2d.shape

    f_hz = normaliser_frequences_hz(f_values_ghz)
    d_arr_mm = np.atleast_1d(distances_mm).astype(float)
    h_m = d_arr_mm * 1e-3 if np.max(d_arr_mm) > 1.0 else d_arr_mm

    F_2d = f_hz[np.newaxis, :]         # (1, N_f)
    H_2d = h_m[:, np.newaxis]          # (N_d, 1)
    delta_z = calculer_decalage_centre_phase(f_hz, params)[np.newaxis, :]
    H_eff = H_2d + delta_z             # (N_d, N_f)

    u_fd = (F_2d * H_eff) / C_LUMIERE
    K1 = (1.0 / (8.0 * np.pi * u_fd)) * np.exp(-1j * 4.0 * np.pi * u_fd)
    K2 = K1 ** 2

    masque_d = d_arr_mm >= d_min_mm
    if np.sum(masque_d) < 4:
        masque_d = np.ones(n_d, dtype=bool)
    n_d_val = int(np.sum(masque_d))

    if n_d_val >= 4:
        K1_val = K1[masque_d, :]
        K2_val = K2[masque_d, :]
        G_val = Gamma_2d[masque_d, :]

        s1 = np.sqrt(np.mean(np.abs(K1_val) ** 2, axis=0, keepdims=True))
        s2 = np.sqrt(np.mean(np.abs(K2_val) ** 2, axis=0, keepdims=True))
        Ones = np.ones_like(K1_val)
        K1_n = K1_val / s1
        K2_n = K2_val / s2

        if eliminer_double_rebond and n_d_val >= 6:
            A_stack = np.stack([Ones.T, K1_n.T, K2_n.T], axis=-1)
        else:
            A_stack = np.stack([Ones.T, K1_n.T], axis=-1)

        Y_stack = G_val.T[:, :, np.newaxis]
        A_pinv = np.linalg.pinv(A_stack)
        Coeffs_n = np.matmul(A_pinv, Y_stack)[:, :, 0]

        gamma_iso_fit = Coeffs_n[:, 0]
        t1_fit = Coeffs_n[:, 1] / s1[0, :]
        t2_fit = (Coeffs_n[:, 2] / s2[0, :]) if (eliminer_double_rebond and n_d_val >= 6) else np.zeros(n_f, dtype=complex)
    else:
        gamma_iso_fit = Gamma_iso_externe[0, :] if Gamma_iso_externe is not None else np.zeros(n_f, dtype=complex)
        t1_fit = np.mean((Gamma_2d - gamma_iso_fit[np.newaxis, :]) / K1, axis=0)
        t2_fit = np.zeros(n_f, dtype=complex)

    gamma_ref_mismatch = Gamma_iso_externe[0, :] if Gamma_iso_externe is not None else gamma_iso_fit
    mismatch_lin = np.maximum(1.0 - np.abs(gamma_ref_mismatch) ** 2, 1e-15)

    # Le terme de désadaptation 1 - |Gamma_iso(f)|^2 contient lui-même la résonance interne à 2.6 GHz !
    # En lissant ce terme de Mismatch avec le même filtre à 25 mm, on empêche le dénominateur
    # de réinjecter une légère ondulation sur le gain final !
    mismatch_dB_lisse = filtrer_ondulations_materiel_fft(
        f_values_ghz, 10.0 * np.log10(mismatch_lin), d_coupure_materiel_mm=d_coupure_materiel_mm
    )
    mismatch_lin_propre = 10.0 ** (mismatch_dB_lisse / 10.0)

    Gamma_1_pur = Gamma_2d - gamma_iso_fit[np.newaxis, :] - t2_fit[np.newaxis, :] * K2
    G_pur_2d_lin = (np.abs(Gamma_1_pur) / np.abs(K1)) / mismatch_lin_propre[np.newaxis, :]
    G_pur_2d_dB = 10.0 * np.log10(np.maximum(G_pur_2d_lin, 1e-15))
    std_pur_dB = np.std(G_pur_2d_dB[masque_d, :], axis=0)

    G_coherent_1d_lin = np.abs(t1_fit) / mismatch_lin_propre
    G_coherent_1d_dB = filtrer_ondulations_materiel_fft(
        f_values_ghz, 10.0 * np.log10(np.maximum(G_coherent_1d_lin, 1e-15)),
        d_coupure_materiel_mm=d_coupure_materiel_mm
    )

    if n_f > 4:
        phase_t1 = np.unwrap(np.angle(t1_fit))
        pente_phase, _ = np.polyfit(f_hz, phase_t1, 1)
        L_int_m = np.abs(-pente_phase * C_LUMIERE / (4.0 * np.pi))
    else:
        L_int_m = 0.0

    return G_pur_2d_dB, G_coherent_1d_dB, std_pur_dB, L_int_m * 1e3, H_eff


def calculer_gain_universel_2d_moyenne_glissante(Gamma_complex, f_values_ghz, distances_mm, params,
                                                 d_min_mm=0.0, Gamma_iso_externe=None,
                                                 eliminer_double_rebond=True, nb_pts_lissage_freq=67):
    """
    Formule universelle cohérente G(f, d) avec lissage par moyenne glissante complexe :
        K(f, d) = [c / (8 * pi * f * H_eff)] * exp(-j * 4 * pi * f * H_eff / c)
        Gamma(f, d) = Gamma_iso(f) + T1(f) * K(f, d) + T2(f) * K(f, d)^2

    Renvoie :
      - G_pur_2d_dB       : (N_distances, N_frequences) Gain G(f, d) purifié en chaque point
      - G_coherent_1d_dB  : (N_frequences,) Gain extrait par projection spatiale complexe
      - G_univ_lisse_dB   : (N_frequences,) Gain universel 2D (démodulé en d ET en f par moyenne glissante)
      - std_pur_dB        : (N_frequences,) Écart-type résiduel sur les distances (pour d >= d_min_mm)
      - L_int_mm          : Longueur électrique interne estimée de l'antenne (en mm)
      - H_eff             : (N_distances, N_frequences) Hauteur effective en mètres
    """
    Gamma_2d = Gamma_complex[0, :, :]  # (N_d, N_f)
    n_d, n_f = Gamma_2d.shape

    f_hz = normaliser_frequences_hz(f_values_ghz)
    d_arr_mm = np.atleast_1d(distances_mm).astype(float)
    h_m = d_arr_mm * 1e-3 if np.max(d_arr_mm) > 1.0 else d_arr_mm

    F_2d = f_hz[np.newaxis, :]         # (1, N_f)
    H_2d = h_m[:, np.newaxis]          # (N_d, 1)
    delta_z = calculer_decalage_centre_phase(f_hz, params)[np.newaxis, :]
    H_eff = H_2d + delta_z             # (N_d, N_f)

    # 1. Noyau universel de propagation K(f, d) couplant amplitude (1/u) et phase (exp(-j*4*pi*u))
    u_fd = (F_2d * H_eff) / C_LUMIERE
    K1 = (1.0 / (8.0 * np.pi * u_fd)) * np.exp(-1j * 4.0 * np.pi * u_fd)  # (N_d, N_f)
    K2 = K1 ** 2                                                          # Double rebond

    # Sélection des distances valides (d >= d_min_mm) pour la résolution aux moindres carrés
    masque_d = d_arr_mm >= d_min_mm
    if np.sum(masque_d) < 4:
        masque_d = np.ones(n_d, dtype=bool)
    n_d_val = int(np.sum(masque_d))

    # 2. Résolution cohérente vectorisée (avec pré-conditionnement RMS des colonnes)
    if n_d_val >= 4:
        K1_val = K1[masque_d, :]
        K2_val = K2[masque_d, :]
        G_val = Gamma_2d[masque_d, :]

        s1 = np.sqrt(np.mean(np.abs(K1_val) ** 2, axis=0, keepdims=True))  # (1, N_f)
        s2 = np.sqrt(np.mean(np.abs(K2_val) ** 2, axis=0, keepdims=True))  # (1, N_f)
        Ones = np.ones_like(K1_val)
        K1_n = K1_val / s1
        K2_n = K2_val / s2

        if eliminer_double_rebond and n_d_val >= 6:
            A_stack = np.stack([Ones.T, K1_n.T, K2_n.T], axis=-1)          # (N_f, N_d_val, 3)
        else:
            A_stack = np.stack([Ones.T, K1_n.T], axis=-1)                  # (N_f, N_d_val, 2)

        Y_stack = G_val.T[:, :, np.newaxis]                                # (N_f, N_d_val, 1)
        A_pinv = np.linalg.pinv(A_stack)                                   # Pseudo-inverse (cond ~ 1.1)
        Coeffs_n = np.matmul(A_pinv, Y_stack)[:, :, 0]

        gamma_iso_fit = Coeffs_n[:, 0]
        t1_fit = Coeffs_n[:, 1] / s1[0, :]
        t2_fit = (Coeffs_n[:, 2] / s2[0, :]) if (eliminer_double_rebond and n_d_val >= 6) else np.zeros(n_f, dtype=complex)
    else:
        gamma_iso_fit = Gamma_iso_externe[0, :] if Gamma_iso_externe is not None else np.zeros(n_f, dtype=complex)
        t1_fit = np.mean((Gamma_2d - gamma_iso_fit[np.newaxis, :]) / K1, axis=0)
        t2_fit = np.zeros(n_f, dtype=complex)

    # Si un fichier vide.s1p externe est fourni, on peut l'utiliser pour le terme Mismatch (1 - |Gamma_iso|^2)
    gamma_ref_mismatch = Gamma_iso_externe[0, :] if Gamma_iso_externe is not None else gamma_iso_fit
    mismatch_lin = np.maximum(1.0 - np.abs(gamma_ref_mismatch) ** 2, 1e-15)

    # 3. Formule générale ponctuelle G(f, d) purifiée de Gamma_iso et du double rebond K^2
    Gamma_1_pur = Gamma_2d - gamma_iso_fit[np.newaxis, :] - t2_fit[np.newaxis, :] * K2
    G_pur_2d_lin = (np.abs(Gamma_1_pur) / np.abs(K1)) / mismatch_lin[np.newaxis, :]
    G_pur_2d_dB = 10.0 * np.log10(np.maximum(G_pur_2d_lin, 1e-15))
    std_pur_dB = np.std(G_pur_2d_dB[masque_d, :], axis=0)

    # Gain cohérent 1D (issu directement du projecteur spatial complexe T1(f))
    G_coherent_1d_lin = np.abs(t1_fit) / mismatch_lin
    G_coherent_1d_dB = 10.0 * np.log10(np.maximum(G_coherent_1d_lin, 1e-15))

    # 4. Démodulation fréquentielle cohérente (compensation de la longueur interne L_int du cornet)
    if n_f > 4:
        phase_t1 = np.unwrap(np.angle(t1_fit))
        pente_phase, ordonnee_phase = np.polyfit(f_hz, phase_t1, 1)
        L_int_m = np.abs(-pente_phase * C_LUMIERE / (4.0 * np.pi))

        # Alignement de la phase interne pour moyenner T1(f) en COMPLEXE sans biais quadratique
        t1_aligne = t1_fit * np.exp(-1j * (pente_phase * f_hz + ordonnee_phase))
        nb_pts = min(max(int(nb_pts_lissage_freq) | 1, 1), n_f)
        if nb_pts > 1:
            demi = nb_pts // 2
            t1_pad = np.pad(t1_aligne, demi, mode='reflect')
            kernel = np.ones(nb_pts) / nb_pts
            t1_lisse = np.convolve(t1_pad, kernel, mode='valid')[:n_f]
        else:
            t1_lisse = t1_aligne
        G_univ_lisse_lin = np.abs(t1_lisse) / mismatch_lin
        G_univ_lisse_dB = 10.0 * np.log10(np.maximum(G_univ_lisse_lin, 1e-15))
    else:
        L_int_m = 0.0
        G_univ_lisse_dB = G_coherent_1d_dB.copy()

    return G_pur_2d_dB, G_coherent_1d_dB, G_univ_lisse_dB, std_pur_dB, L_int_m * 1e3, H_eff


def calculer_fft_gain_lisse(f_values_ghz, gain_dB):
    """
    Calcule la Transformée de Fourier (FFT) d'une courbe de gain fréquentielle
    pour analyser les distances équivalentes des ondulations résiduelles.
    """
    f_hz = f_values_ghz * 1e9
    n = len(f_hz)
    if n < 4:
        return np.array([0.0]), np.array([0.0])

    df = f_hz[1] - f_hz[0]
    signal = 10.0 ** (gain_dB / 10.0)
    signal = signal - np.mean(signal)
    
    fenetre = np.hamming(n)
    signal_fenetre = signal * fenetre
    
    n_fft = 4 * n
    fft_val = np.fft.fft(signal_fenetre, n=n_fft)
    
    freqs_fft = np.fft.fftfreq(n_fft, d=df)
    distance_m = freqs_fft * (C_LUMIERE / 2.0)
    
    masque_pos = (distance_m >= 0.0) & (distance_m <= 1.0)  # De 0 à 1000 mm
    return distance_m[masque_pos], np.abs(fft_val[masque_pos])


# ==============================================================================
# 2. LECTURE ET TRI DES FICHIERS .S1P
# ==============================================================================

def resoudre_chemin(nom_fichier, dossier_mesures):
    """Cherche un fichier d'abord tel quel, puis dans `dossier_mesures`."""
    if nom_fichier is None:
        return None
    if os.path.isfile(nom_fichier):
        return nom_fichier
    chemin_dans_dossier = os.path.join(dossier_mesures, nom_fichier)
    if os.path.isfile(chemin_dans_dossier):
        return chemin_dans_dossier
    return None


def lire_fichier_s1p(filepath):
    """Lit un fichier Touchstone .s1p en décodant automatiquement la ligne '#'."""
    freqs = []
    s11_complex = []
    facteur_freq = 1.0
    fmt = 'RI'
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('!'):
                continue
            if line.startswith('#'):
                tokens = line[1:].upper().split()
                for tok in tokens:
                    if tok == 'GHZ': facteur_freq = 1e9
                    elif tok == 'MHZ': facteur_freq = 1e6
                    elif tok == 'KHZ': facteur_freq = 1e3
                    elif tok == 'HZ': facteur_freq = 1.0
                    elif tok in ('RI', 'MA', 'DB'): fmt = tok
                continue
            
            parts = line.split()
            if len(parts) >= 3:
                freq_hz = float(parts[0]) * facteur_freq
                v1, v2 = float(parts[1]), float(parts[2])
                if fmt == 'RI': val_c = v1 + 1j * v2
                elif fmt == 'MA': val_c = v1 * np.exp(1j * np.radians(v2))
                elif fmt == 'DB': val_c = (10.0 ** (v1 / 20.0)) * np.exp(1j * np.radians(v2))
                freqs.append(freq_hz)
                s11_complex.append(val_c)
                
    return np.array(freqs), np.array(s11_complex)


MOTIF_FICHIER_DISTANCE = re.compile(r'^d(\d+)\.s1p$', re.IGNORECASE)

def extraire_numero(filepath):
    """Extrait l'entier X du nom 'dX.s1p'."""
    match = MOTIF_FICHIER_DISTANCE.match(os.path.basename(filepath))
    return int(match.group(1)) if match else None

def lister_fichiers_distance(dossier):
    """Liste les fichiers dXXX.s1p du dossier, triés par distance croissante."""
    fichiers = [f for f in glob.glob(os.path.join(dossier, "*.s1p")) if extraire_numero(f) is not None]
    return sorted(fichiers, key=extraire_numero)

def charger_dossier_s1p(dossier, facteur_mm=1e-3):
    """Charge tous les fichiers dXXX.s1p et les trie par distance croissante."""
    fichiers_tries = lister_fichiers_distance(dossier)
    if not fichiers_tries:
        raise FileNotFoundError(f"Aucun fichier au format 'dXXX.s1p' trouvé dans '{dossier}'")
    
    liste_s11 = []
    f_hz = None
    print(f"{len(fichiers_tries)} fichiers trouvés dans '{dossier}'. Lecture en cours...")
    for f in fichiers_tries:
        freqs, s11 = lire_fichier_s1p(f)
        if f_hz is None: f_hz = freqs
        elif len(freqs) != len(f_hz) or not np.allclose(freqs, f_hz):
            raise ValueError(f"Grille de fréquences différente dans '{os.path.basename(f)}'.")
        liste_s11.append(s11)
    
    distances_mm = np.array([extraire_numero(f) for f in fichiers_tries], dtype=float) * facteur_mm
    return f_hz, np.array(liste_s11)[np.newaxis, :, :], distances_mm, fichiers_tries


# ==============================================================================
# 2 bis. OUTILS DE MOYENNAGE SPATIAL ET FRÉQUENTIEL
# ==============================================================================

def masque_creux(courbe_gain_dB, fenetre=9, seuil_dB=2.5):
    g = np.asarray(courbe_gain_dB, dtype=float)
    fenetre = max(int(fenetre) | 1, 3)
    demi = fenetre // 2
    g_pad = np.pad(g, demi, mode='edge')
    mediane_locale = np.array([np.median(g_pad[i:i + fenetre]) for i in range(len(g))])
    return (g - mediane_locale) < -seuil_dB


def masque_periodes_entieres(distances_mm, freq_ghz, d_min_mm):
    masque_base = distances_mm >= d_min_mm
    d_val = distances_mm[masque_base]
    if len(d_val) < 4: return masque_base
    demi_lambda_mm = (C_LUMIERE / (2.0 * freq_ghz * 1e9)) * 1e3
    plage_mm = d_val[-1] - d_val[0]
    nb_periodes = int(np.floor(plage_mm / demi_lambda_mm))
    if nb_periodes < 1: return masque_base
    d_max_cible = d_val[0] + nb_periodes * demi_lambda_mm
    pas_moyen = np.mean(np.diff(d_val))
    return (distances_mm >= d_min_mm) & (distances_mm <= (d_max_cible - 0.4 * pas_moyen))


def calculer_courbe_double_balayage(gain_dB_2d, distances_mm, f_values_ghz, d_min_mm,
                                    tronquer_periodes=True, exclure_creux_flag=False,
                                    fenetre_creux=9, seuil_creux_dB=2.5):
    n_dist, n_freq = gain_dB_2d.shape
    gain_moy_spatial_dB = np.zeros(n_freq, dtype=float)
    std_spatial_dB = np.zeros(n_freq, dtype=float)

    masque_base = distances_mm >= d_min_mm
    d_val = distances_mm[masque_base]
    pas_moyen = np.mean(np.diff(d_val)) if len(d_val) > 1 else 0.0
    plage_mm = (d_val[-1] - d_val[0]) if len(d_val) > 1 else 0.0

    for idx_f in range(n_freq):
        f_ghz = f_values_ghz[idx_f]
        courbe_d = gain_dB_2d[:, idx_f]

        if tronquer_periodes and len(d_val) >= 4:
            demi_lambda_mm = (C_LUMIERE / (2.0 * f_ghz * 1e9)) * 1e3
            nb_per = int(np.floor(plage_mm / demi_lambda_mm))
            if nb_per >= 1:
                d_max_cible = d_val[0] + nb_per * demi_lambda_mm
                m_dist = (distances_mm >= d_min_mm) & (distances_mm <= (d_max_cible - 0.4 * pas_moyen))
            else:
                m_dist = masque_base
        else:
            m_dist = masque_base

        m_final = m_dist & ~masque_creux(courbe_d, fenetre_creux, seuil_creux_dB) if exclure_creux_flag else m_dist
        if not np.any(m_final): m_final = m_dist

        zone = courbe_d[m_final]
        gain_moy_spatial_dB[idx_f] = 10.0 * np.log10(np.mean(10.0 ** (zone / 10.0)))
        std_spatial_dB[idx_f] = np.std(zone)

    return gain_moy_spatial_dB, std_spatial_dB


def lisser_courbe_frequence(f_values_ghz, gain_freq_dB, nb_pts_lissage):
    n_f = len(f_values_ghz)
    nb_pts = min(max(int(nb_pts_lissage) | 1, 1), n_f)
    if nb_pts <= 1: return gain_freq_dB.copy()

    gain_lin = 10.0 ** (gain_freq_dB / 10.0)
    demi = nb_pts // 2
    gain_pad = np.pad(gain_lin, demi, mode='reflect')
    kernel = np.ones(nb_pts) / nb_pts
    return 10.0 * np.log10(np.convolve(gain_pad, kernel, mode='valid')[:n_f])


def masque_bande_ghz(f_hz, f_min_ghz=None, f_max_ghz=None):
    f_ghz = np.asarray(f_hz) * 1e-9
    masque = np.ones(f_ghz.shape, dtype=bool)
    if f_min_ghz is not None: masque &= f_ghz >= f_min_ghz
    if f_max_ghz is not None: masque &= f_ghz <= f_max_ghz
    return masque


def indices_frequences_a_tracer(f_ghz, nb_freq=None, frequences_cibles_ghz=None):
    n = len(f_ghz)
    if frequences_cibles_ghz is not None:
        return np.array(sorted(set([int(np.argmin(np.abs(f_ghz - fc))) for fc in frequences_cibles_ghz])), dtype=int)
    if nb_freq is None or nb_freq >= n: return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, max(int(nb_freq), 1))).astype(int))


def extraire_courbe_gain_moyenne_freq(gain_dB_2d, f_values_ghz, idx_centre, nb_pts_moy_freq=1):
    n_f = len(f_values_ghz)
    nb_pts = max(int(nb_pts_moy_freq), 1)
    if nb_pts == 1 or n_f == 1: return gain_dB_2d[:, idx_centre], f_values_ghz[idx_centre], 0.0
    f_cible = f_values_ghz[idx_centre]
    idx_proches = np.sort(np.argsort(np.abs(f_values_ghz - f_cible))[:min(nb_pts, n_f)])
    gains_lin = 10.0 ** (gain_dB_2d[:, idx_proches] / 10.0)
    return 10.0 * np.log10(np.mean(gains_lin, axis=1)), np.mean(f_values_ghz[idx_proches]), (f_values_ghz[idx_proches[-1]] - f_values_ghz[idx_proches[0]]) * 1e3


def lire_iso_sur_grille(fichier_iso, f_hz_cible):
    f_iso, s11_iso = lire_fichier_s1p(fichier_iso)
    if len(f_iso) == len(f_hz_cible) and np.allclose(f_iso, f_hz_cible): return s11_iso[np.newaxis, :]
    return (np.interp(f_hz_cible, f_iso, s11_iso.real) + 1j * np.interp(f_hz_cible, f_iso, s11_iso.imag))[np.newaxis, :]


def tracer_courbe_constructeur_sas573(f_min_ghz=None, f_max_ghz=None):
    """Trace la courbe de référence du cornet A.H. Systems SAS-573 issue de la datasheet."""
    masque = np.ones_like(SAS_573_FREQ_GHZ, dtype=bool)
    if f_min_ghz is not None:
        masque &= SAS_573_FREQ_GHZ >= f_min_ghz
    if f_max_ghz is not None:
        masque &= SAS_573_FREQ_GHZ <= f_max_ghz
    if np.any(masque):
        plt.plot(
            SAS_573_FREQ_GHZ[masque], SAS_573_GAIN_DBI[masque],
            color='darkorange', marker='s', markersize=1.5, linewidth=1.5, linestyle='-',
            label="Gain Constructeur A.H. Systems SAS-573 (Datasheet)"
        )


# ==============================================================================
# 3. SCRIPT PRINCIPAL (CHOIX DU MODE DE MESURE ET DU MODE DE LISSAGE)
# ==============================================================================

if __name__ == "__main__":
    # --------------------------------------------------------------------------
    # CHOIX DU MODE DE MESURE :
    #   - "simple_distance"  : Gain vs Distance (pour 1 ou N fréquences choisies)
    #   - "simple_frequence" : Gain vs Fréquence (à partir d'1 fichier à distance fixe)
    #   - "double"           : Double balayage classique + superposition universelle
    #   - "universel"        : Formule universelle cohérente G(f, d)
    # --------------------------------------------------------------------------
    MODE_MESURE = "double"             # "simple_distance", "simple_frequence", "double" ou "universel"

    # --------------------------------------------------------------------------
    # CHOIX DU MODE DE LISSAGE :
    #   - "gating"            : Filtrage IFFT Time-Gating VNA sur S11 + filtre FFT
    #   - "moyenne_glissante" : Lissage fréquentiel par moyenne glissante
    # --------------------------------------------------------------------------
    MODE_LISSAGE = "gating"            # "gating" ou "moyenne_glissante"
    
    dossier_mesures = "./TEST395-407"  # Dossier contenant les fichiers dXXX.s1p
    facteur_distance_mm = 1e-3         # Nom de fichier -> mm : d245000.s1p = 245000 * 1e-3 = 245.0 mm
    fichier_iso = None                 # Fichier .s1p en espace libre (optionnel)
    mode_iso_defaut = "moyenne"        

    f_min_ghz = 50.0
    f_max_ghz = 65.0

    # --- Activation de la courbe de référence Constructeur SAS-573 (True / False) --- 40GHz
    afficher_gain_constructeur_sas573 = True

    params = {
        'corr_centre_phase': True,
        'delta_z_cornet_m': 0.045      # Profondeur du centre de phase dans le cornet (75 mm)
    }

    # --- Paramètres de filtrage sur S11 et de moyennage spatial ---
    tronquer_periodes_entieres = True  
    d_min_moyenne_mm = 0.0             
    exclure_creux = False              
    fenetre_creux = 9
    seuil_creux_dB = 2.5
    eliminer_double_rebond = True      

    # Coupure basse sur l'IFFT du S11 (en mm) - utilisé en mode "gating"
    d_coupure_s11_materiel_mm = 2.0

    # --- Paramètres spécifiques au mode "simple_distance" ---
    nb_frequences_a_tracer = None
    frequences_cibles_ghz = [30.0, 35.0, 40.0]  
    nb_pts_moy_freq = 15                  

    # --- Paramètres spécifiques au mode "simple_frequence" ---
    d_fixe_mm = 400.0
    fichier_mesure_fixe = "d400000.s1p"
    fenetre_lissage_freq = 45          # Utilisé en mode "moyenne_glissante"

    # --- Paramètres spécifiques aux modes "double" et "universel" ---
    lissage_freq_auto_ripple = True    # Utilisé en mode "moyenne_glissante"
    fenetre_lissage_double_manuel = 67 # Utilisé en mode "moyenne_glissante"
    frequences_rapport_ghz = [26.5, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0]

    # Options d'affichage pour l'IFFT des fichiers S11 (gating) ou la FFT après lissage (moyenne_glissante)
    afficher_fft_s11 = True
    afficher_fft_apres_lissage = True


    if MODE_LISSAGE not in ("gating", "moyenne_glissante"):
        raise ValueError("MODE_LISSAGE doit être 'gating' ou 'moyenne_glissante'.")


    # ==========================================================================
    # MODE 1 : SIMPLE DISTANCE
    # ==========================================================================
    if MODE_MESURE in ("simple_distance", "plaque_mobile"):
        f_hz, Gamma_complex_brut, distances_mm, fichiers = charger_dossier_s1p(dossier_mesures, facteur_mm=facteur_distance_mm)
        masque = masque_bande_ghz(f_hz, f_min_ghz, f_max_ghz)
        f_hz, Gamma_complex_brut = f_hz[masque], Gamma_complex_brut[:, :, masque]
        f_values_ghz, h_values_m = f_hz * 1e-9, distances_mm * 1e-3

        if MODE_LISSAGE == "gating":
            Gamma_complex_utilise, _, _, _, _ = filtrer_s11_ifft_vna_2d(
                Gamma_complex_brut, f_hz, distances_mm, params, d_coupure_basse_mm=d_coupure_s11_materiel_mm
            )
            titre_mode = "Mode Simple Distance : Gain en fonction de la position (calculé sur S11 filtré)"
        else:
            Gamma_complex_utilise = Gamma_complex_brut
            titre_mode = "Mode Simple Distance : Gain en fonction de la position"

        chemin_iso_reel = resoudre_chemin(fichier_iso, dossier_mesures)
        Gamma_iso = lire_iso_sur_grille(chemin_iso_reel, f_hz) if chemin_iso_reel else (
            estimer_gamma_iso_spatial(Gamma_complex_utilise, distances_mm, f_hz, d_min_moyenne_mm) if mode_iso_defaut == "moyenne" else np.zeros((1, len(f_hz)), dtype=complex)
        )

        gain_dB, _ = calculer_gain(Gamma_complex_utilise, Gamma_iso, f_values_ghz, h_values_m, params)
        gain_dB_2d = gain_dB[0, :, :]
        idx_cibles = indices_frequences_a_tracer(f_values_ghz, nb_frequences_a_tracer, frequences_cibles_ghz)

        plt.figure(figsize=(10, 6))
        for idx_c in idx_cibles:
            courbe_gain, freq_ghz, bw_mhz = extraire_courbe_gain_moyenne_freq(gain_dB_2d, f_values_ghz, idx_c, nb_pts_moy_freq)
            masque_dist = masque_periodes_entieres(distances_mm, freq_ghz, d_min_moyenne_mm) if tronquer_periodes_entieres else (distances_mm >= d_min_moyenne_mm)
            zone_moy = courbe_gain[masque_dist]
            moy_lin_dB = 10.0 * np.log10(np.mean(10.0 ** (zone_moy / 10.0)))
            plt.plot(distances_mm, courbe_gain, marker='o', linestyle='-', label=f"{freq_ghz:.3f} GHz (Moy: {moy_lin_dB:.2f} dBi)")

        plt.title(titre_mode)
        plt.xlabel("Distance ouverture-plaque (mm)")
        plt.ylabel("Gain (dBi)")
        plt.grid(True, linestyle="--")
        plt.legend()
        plt.tight_layout()
        plt.show()


    # ==========================================================================
    # MODE 2 : SIMPLE FRÉQUENCE
    # ==========================================================================
    elif MODE_MESURE in ("simple_frequence", "plaque_fixe"):
        chemin_mesure = resoudre_chemin(fichier_mesure_fixe, dossier_mesures)
        if chemin_mesure is None:
            fichiers_dispo = lister_fichiers_distance(dossier_mesures)
            if not fichiers_dispo:
                raise FileNotFoundError("Aucun fichier 'dXXX.s1p' trouvé.")
            chemin_mesure = fichiers_dispo[0]
        f_hz, s11_mesure = lire_fichier_s1p(chemin_mesure)
        if d_fixe_mm is None: d_fixe_mm = extraire_numero(chemin_mesure) * facteur_distance_mm

        masque = masque_bande_ghz(f_hz, f_min_ghz, f_max_ghz)
        f_hz, s11_mesure = f_hz[masque], s11_mesure[masque]

        Gamma_complex_brut = s11_mesure[np.newaxis, np.newaxis, :]
        h_values_m, f_values_ghz = np.array([d_fixe_mm * 1e-3]), f_hz * 1e-9

        chemin_iso_reel = resoudre_chemin(fichier_iso, dossier_mesures)
        Gamma_iso = lire_iso_sur_grille(chemin_iso_reel, f_hz) if chemin_iso_reel else np.full((1, len(f_hz)), np.mean(s11_mesure), dtype=complex)

        gain_brut_dB, _ = calculer_gain(Gamma_complex_brut, Gamma_iso, f_values_ghz, h_values_m, params)
        gain_freq_dB = gain_brut_dB[0, 0, :]

        plt.figure(figsize=(10, 6))
        if MODE_LISSAGE == "gating":
            gain_filtre_dB = filtrer_ondulations_materiel_fft(f_values_ghz, gain_freq_dB, d_coupure_materiel_mm=d_coupure_s11_materiel_mm)
            plt.plot(f_values_ghz, gain_freq_dB, alpha=0.4, label="Gain issu du S11 brut")
            plt.plot(f_values_ghz, gain_filtre_dB, color='red', linewidth=2.2, label="Gain issu du S11 filtré")
        else:
            gain_lisse_dB = lisser_courbe_frequence(f_values_ghz, gain_freq_dB, fenetre_lissage_freq)
            gain_moy_lin_dB = 10.0 * np.log10(np.mean(10.0 ** (gain_freq_dB / 10.0)))
            plt.plot(f_values_ghz, gain_freq_dB, alpha=0.4, label="Gain brut")
            plt.plot(f_values_ghz, gain_lisse_dB, color='red', linewidth=2.2, label="Gain lissé")
            plt.axhline(gain_moy_lin_dB, color='black', linestyle='--', label=f"Moyenne : {gain_moy_lin_dB:.2f} dBi")

        if afficher_gain_constructeur_sas573:
            tracer_courbe_constructeur_sas573(f_min_ghz, f_max_ghz)
        plt.title(f"Mode Simple Fréquence (d = {d_fixe_mm:.1f} mm) - Lissage : {MODE_LISSAGE}")
        plt.xlabel("Fréquence (GHz)")
        plt.ylabel("Gain (dBi)")
        plt.grid(True, linestyle="--")
        plt.legend()
        plt.tight_layout()
        plt.show()


    # ==========================================================================
    # MODE 3 & MODE 4 : "double" ET "universel"
    # ==========================================================================
    elif MODE_MESURE in ("double", "universel"):
        f_hz, Gamma_complex_brut, distances_mm, fichiers = charger_dossier_s1p(dossier_mesures, facteur_mm=facteur_distance_mm)
        masque = masque_bande_ghz(f_hz, f_min_ghz, f_max_ghz)
        f_hz, Gamma_complex_brut = f_hz[masque], Gamma_complex_brut[:, :, masque]
        f_values_ghz, h_values_m = f_hz * 1e-9, distances_mm * 1e-3

        chemin_iso_reel = resoudre_chemin(fichier_iso, dossier_mesures)
        if chemin_iso_reel is not None:
            print(f"Référence espace libre chargée depuis : '{chemin_iso_reel}'")
            Gamma_iso_ext = lire_iso_sur_grille(chemin_iso_reel, f_hz)
        else:
            Gamma_iso_ext = None

        # ----------------------------------------------------------------------
        # SOUS-CAS 1 : LISSAGE PAR TIME-GATING ("gating")
        # ----------------------------------------------------------------------
        if MODE_LISSAGE == "gating":
            # 1. Calcul de référence sur les fichiers S11 BRUTS
            G_pur_brut_2d_dB, G_coherent_brut_1d_dB, std_brut_dB, L_int_mm, H_eff_2d = calculer_gain_universel_2d(
                Gamma_complex_brut, f_values_ghz, distances_mm, params,
                d_min_mm=d_min_moyenne_mm,
                Gamma_iso_externe=Gamma_iso_ext,
                eliminer_double_rebond=eliminer_double_rebond,
                d_coupure_materiel_mm=5000.0  # Pas de coupure pour garder la courbe brute intacte
            )
            gain_moy_s11_brut_dB, std_spatial_brut_dB = calculer_courbe_double_balayage(
                G_pur_brut_2d_dB, distances_mm, f_values_ghz, d_min_moyenne_mm,
                tronquer_periodes_entieres, exclure_creux, fenetre_creux, seuil_creux_dB
            )

            # 2. FILTRAGE DIRECT SUR LES FICHIERS S11 + CALCUL DE LA VRAIE IFFT VNA (np.fft.ifft)
            Gamma_complex_filtre, dist_ifft_s11_mm, spec_ifft_brut_dB, spec_ifft_filtre_dB, L_pic_plaque_mm = filtrer_s11_ifft_vna_2d(
                Gamma_complex_brut, f_hz, distances_mm, params,
                d_coupure_basse_mm=d_coupure_s11_materiel_mm,
                egaliser_cavite_interne=True
            )

            # 3. Calcul du Gain à partir des fichiers S11 FILTRÉS (avec nettoyage du terme de Mismatch)
            G_pur_filtre_2d_dB, G_univ_s11_filtre_dB, std_filtre_dB, _, _ = calculer_gain_universel_2d(
                Gamma_complex_filtre, f_values_ghz, distances_mm, params,
                d_min_mm=d_min_moyenne_mm,
                Gamma_iso_externe=Gamma_iso_ext,
                eliminer_double_rebond=eliminer_double_rebond,
                d_coupure_materiel_mm=d_coupure_s11_materiel_mm
            )
            gain_double_intermediaire_dB, std_spatial_filtre_dB = calculer_courbe_double_balayage(
                G_pur_filtre_2d_dB, distances_mm, f_values_ghz, d_min_moyenne_mm,
                tronquer_periodes_entieres, exclure_creux, fenetre_creux, seuil_creux_dB
            )
            # Suppression finale de toute ondulation résiduelle de troncature spatiale
            gain_double_s11_filtre_dB = filtrer_ondulations_materiel_fft(
                f_values_ghz, gain_double_intermediaire_dB, d_coupure_materiel_mm=d_coupure_s11_materiel_mm
            )

            # Interpolation du gain constructeur SAS-573 sur la grille fréquentielle pour le tableau
            gain_sas573_interp = np.interp(f_values_ghz, SAS_573_FREQ_GHZ, SAS_573_GAIN_DBI)

            # Affichage du tableau comparatif dans la console
            print(f"\n================ RÉSULTATS MODE {MODE_MESURE.upper()} (IFFT VNA SUR S11) ================")
            print(f"Plage de distances      : {distances_mm.min():.1f} à {distances_mm.max():.1f} mm ({len(distances_mm)} fichiers .s1p)")
            print(f"Pic de la plaque (IFFT) : détecté à L = {L_pic_plaque_mm:.1f} mm (distance ouverture + L_int cornet/adaptateur)")
            print(f"Filtre sur fichiers S11 : coupure réflexions < {d_coupure_s11_materiel_mm:.0f} mm + cavité 2.6 GHz (~57.7 mm)")
            print(f"Écart-type spatial moy. : S11 brut = ±{np.mean(std_spatial_brut_dB):.2f} dB  -->  S11 filtré = ±{np.mean(std_spatial_filtre_dB):.2f} dB")
            print("-" * 98)
            print(f"{'Fréq (GHz)':>10} | {'Gain S11 Brut (dBi)':>19} | {'Gain S11 Filtré (dBi)':>21} | {'SAS-573 Datasheet (dBi)':>23} | {'Écart / SAS-573 (dB)':>20}")
            print("-" * 98)
            for f_cible in frequences_rapport_ghz:
                if f_values_ghz.min() <= f_cible <= f_values_ghz.max():
                    idx = int(np.argmin(np.abs(f_values_ghz - f_cible)))
                    g_retenu = G_univ_s11_filtre_dB[idx] if MODE_MESURE == "universel" else gain_double_s11_filtre_dB[idx]
                    g_brut = G_coherent_brut_1d_dB[idx] if MODE_MESURE == "universel" else gain_moy_s11_brut_dB[idx]
                    ecart_ref = g_retenu - gain_sas573_interp[idx]
                    print(f"{f_values_ghz[idx]:10.3f} | {g_brut:19.2f} | {g_retenu:21.2f} | "
                          f"{gain_sas573_interp[idx]:23.2f} | {ecart_ref:+20.2f}")
            print("=" * 98)

            # Tracé Graphique 1 : Courbes de Gain issues des S11 bruts vs S11 filtrés + SAS-573
            plt.figure(figsize=(11, 5.8))
            if MODE_MESURE == "universel":
                plt.fill_between(
                    f_values_ghz,
                    G_coherent_brut_1d_dB - std_brut_dB,
                    G_coherent_brut_1d_dB + std_brut_dB,
                    color='mediumseagreen', alpha=0.2,
                    label="Enveloppe spatiale sur S11 brut (±1 std)"
                )
                plt.plot(
                    f_values_ghz, G_coherent_brut_1d_dB,
                    color='seagreen', alpha=0.55, linewidth=1.1,
                    label="Gain Universel issu des S11 bruts (contient l'ondulation matériel de 2.6 GHz)"
                )
                plt.plot(
                    f_values_ghz, G_univ_s11_filtre_dB,
                    color='darkgreen', linewidth=2.5,
                    label="Gain Universel issu des S11 filtrés (sans ondulation)"
                )
                plt.plot(
                    f_values_ghz, gain_double_s11_filtre_dB,
                    color='crimson', linestyle='--', linewidth=1.6, alpha=0.85,
                    label="Gain Double Balayage issu des S11 filtrés"
                )
            else:
                plt.fill_between(
                    f_values_ghz,
                    gain_moy_s11_brut_dB - std_spatial_brut_dB,
                    gain_moy_s11_brut_dB + std_spatial_brut_dB,
                    color='steelblue', alpha=0.2,
                    label="Enveloppe d'ondulation spatiale sur S11 brut (±1 std)"
                )
                plt.plot(
                    f_values_ghz, gain_moy_s11_brut_dB,
                    color='steelblue', alpha=0.65, linewidth=1.1,
                    label="Gain Double Balayage sur S11 bruts (avec ondulation matériel de 2.6 GHz)"
                )
                plt.plot(
                    f_values_ghz, gain_double_s11_filtre_dB,
                    color='crimson', linewidth=2.4,
                    label="Gain Double Balayage calculé sur S11 filtrés (sans ondulation)"
                )
                plt.plot(
                    f_values_ghz, G_univ_s11_filtre_dB,
                    color='darkgreen', linestyle='--', linewidth=1.8,
                    label="Gain Universel 2D calculé sur S11 filtrés"
                )

            if afficher_gain_constructeur_sas573:
                tracer_courbe_constructeur_sas573(f_min_ghz, f_max_ghz)

            plt.title(f"Mode {MODE_MESURE.capitalize()} ({distances_mm.min():.1f}-{distances_mm.max():.1f} mm) : "
                      f"Gain calculé après filtrage des fichiers S11 ({f_values_ghz.min():.1f}-{f_values_ghz.max():.1f} GHz)")
            plt.xlabel("Fréquence (GHz)")
            plt.ylabel("Gain (dBi)")
            plt.grid(True, which="both", linestyle="--", alpha=0.7)
            plt.legend(loc="best", fontsize=8.5)
            plt.tight_layout()
            plt.show()

            # Tracé Graphique 2 : VRAIE IFFT VNA DES FICHIERS S11 (en dB, avec le pic de la plaque visible !)
            if afficher_fft_s11:
                plt.figure(figsize=(11, 4.5))
                plt.plot(dist_ifft_s11_mm, spec_ifft_brut_dB, color='steelblue', alpha=0.8, linewidth=1.4,
                         label="IFFT VNA du S11 brut (réflexions antenne < 100 mm + pic de la plaque visible)")
                plt.plot(dist_ifft_s11_mm, spec_ifft_filtre_dB, color='crimson', linewidth=2.1,
                         label=f"IFFT VNA du S11 filtré (Time-Gating centré sur le pic de la plaque à {L_pic_plaque_mm:.1f} mm)")
                plt.axvline(d_coupure_s11_materiel_mm, color='green', linestyle='-.', linewidth=1.4,
                            label=f"Coupure réflexions internes (< {d_coupure_s11_materiel_mm:.0f} mm)")
                plt.axvline(57.65, color='red', linestyle=':', linewidth=1.6,
                            label="Cavité interne 2.6 GHz (~57.7 mm)")
                plt.axvline(L_pic_plaque_mm, color='black', linestyle='--', linewidth=1.6,
                            label=f"Pic de la plaque métallique (~{L_pic_plaque_mm:.1f} mm)")
                plt.title("Transformée de Fourier Inverse (IFFT type VNA) des fichiers S11 (en dB)")
                plt.xlabel("Distance physique VNA L = c * t / 2 (mm)")
                plt.ylabel("Amplitude IFFT |S11(t)| (dB)")
                plt.ylim( max(np.min(spec_ifft_brut_dB), -95.0), np.max(spec_ifft_brut_dB) + 5.0 )
                plt.xlim(0, max(650.0, L_pic_plaque_mm * 1.25))
                plt.grid(True, linestyle="--", alpha=0.7)
                plt.legend(loc="best", fontsize=8.5)
                plt.tight_layout()
                plt.show()

        # ----------------------------------------------------------------------
        # SOUS-CAS 2 : LISSAGE PAR MOYENNE GLISSANTE ("moyenne_glissante")
        # ----------------------------------------------------------------------
        elif MODE_LISSAGE == "moyenne_glissante":
            Gamma_iso_classique = Gamma_iso_ext if Gamma_iso_ext is not None else (
                estimer_gamma_iso_spatial(Gamma_complex_brut, distances_mm, f_hz, d_min_moyenne_mm)
                if mode_iso_defaut == "moyenne" else np.zeros((1, len(f_hz)), dtype=complex)
            )

            # A. Calcul du mode "double" classique (moyenne de puissance incohérente)
            gain_dB, H_eff_2d = calculer_gain(Gamma_complex_brut, Gamma_iso_classique, f_values_ghz, h_values_m, params)
            gain_dB_2d = gain_dB[0, :, :]

            gain_moy_spatial_dB, std_spatial_dB = calculer_courbe_double_balayage(
                gain_dB_2d, distances_mm, f_values_ghz, d_min_moyenne_mm,
                tronquer_periodes_entieres, exclure_creux, fenetre_creux, seuil_creux_dB
            )

            pas_freq_hz = np.mean(np.diff(f_hz)) if len(f_hz) > 1 else 1.0
            h_eff_moy_m = np.mean(H_eff_2d)
            periode_ripple_hz = C_LUMIERE / (2.0 * h_eff_moy_m)
            nb_pts_lissage = max(int(np.round(periode_ripple_hz / pas_freq_hz)) | 1, 3) if lissage_freq_auto_ripple else max(int(fenetre_lissage_double_manuel) | 1, 1)
            largeur_lissage_mhz = (nb_pts_lissage - 1) * pas_freq_hz * 1e-6

            gain_double_lisse_dB = lisser_courbe_frequence(f_values_ghz, gain_moy_spatial_dB, nb_pts_lissage)

            # B. Calcul de la formule universelle cohérente G(f, d) avec moyenne glissante
            G_pur_2d_dB, G_coherent_1d_dB, G_univ_lisse_dB, std_pur_dB, L_int_mm, _ = calculer_gain_universel_2d_moyenne_glissante(
                Gamma_complex_brut, f_values_ghz, distances_mm, params,
                d_min_mm=d_min_moyenne_mm,
                Gamma_iso_externe=Gamma_iso_ext,
                eliminer_double_rebond=eliminer_double_rebond,
                nb_pts_lissage_freq=nb_pts_lissage
            )

            periode_interne_ghz = (C_LUMIERE / (2.0 * (L_int_mm * 1e-3))) * 1e-9 if L_int_mm > 1.0 else 0.0

            # Affichage du tableau comparatif dans la console
            print(f"\n================ RÉSULTATS MODE {MODE_MESURE.upper()} (MOYENNE GLISSANTE) ================")
            print(f"Plage de distances      : {distances_mm.min():.1f} à {distances_mm.max():.1f} mm ({len(distances_mm)} positions)")
            print(f"Lissage fréquentiel     : {nb_pts_lissage} points ({largeur_lissage_mhz:.1f} MHz)")
            print(f"Longueur interne cornet : L_int = {L_int_mm:.1f} mm (période d'ondulation interne ~ {periode_interne_ghz:.2f} GHz)")
            print(f"Écart-type spatial moy. : Classique = ±{np.mean(std_spatial_dB):.2f} dB  -->  Universel purifié = ±{np.mean(std_pur_dB):.2f} dB")
            print("-" * 86)
            print(f"{'Fréq (GHz)':>10} | {'Cohérent 1D (dBi)':>18} | {'Universel 2D (dBi)':>19} | {'Double Classique (dBi)':>22} | {'Std Univ (dB)':>13}")
            print("-" * 86)
            for f_cible in frequences_rapport_ghz:
                if f_values_ghz.min() <= f_cible <= f_values_ghz.max():
                    idx = int(np.argmin(np.abs(f_values_ghz - f_cible)))
                    print(f"{f_values_ghz[idx]:10.3f} | {G_coherent_1d_dB[idx]:18.2f} | "
                          f"{G_univ_lisse_dB[idx]:19.2f} | {gain_double_lisse_dB[idx]:22.2f} | ±{std_pur_dB[idx]:11.2f}")
            print("=" * 86)

            # Tracé selon le mode choisi ("universel" ou "double")
            plt.figure(figsize=(11, 5.5))
            if MODE_MESURE == "universel":
                plt.fill_between(
                    f_values_ghz,
                    G_coherent_1d_dB - std_pur_dB,
                    G_coherent_1d_dB + std_pur_dB,
                    color='mediumseagreen', alpha=0.22,
                    label="Enveloppe spatiale purifiée G(f,d) (±1 std après retrait Gamma_iso & double rebond)"
                )
                plt.plot(
                    f_values_ghz, G_coherent_1d_dB,
                    color='seagreen', alpha=0.6, linewidth=1.0,
                    label="Gain cohérent 1D (Projection complexe sur K(f,d) sans lissage fréquentiel)"
                )
                plt.plot(
                    f_values_ghz, G_univ_lisse_dB,
                    color='darkgreen', linewidth=2.5,
                    label=f"Gain Universel G(f,d) (Démodulation 2D + Lissage complexe {largeur_lissage_mhz:.0f} MHz)"
                )
                plt.plot(
                    f_values_ghz, gain_double_lisse_dB,
                    color='crimson', linestyle='--', linewidth=1.6, alpha=0.85,
                    label="Gain Double Balayage classique (Moyenne de puissance incohérente)"
                )
                plt.title(f"Mode Universel Cohérent G(f,d) ({distances_mm.min():.1f}-{distances_mm.max():.1f} mm) : "
                          f"Gain du cornet de {f_values_ghz.min():.1f} à {f_values_ghz.max():.1f} GHz")
                courbe_pour_fft = G_univ_lisse_dB
            else:
                plt.fill_between(
                    f_values_ghz,
                    gain_moy_spatial_dB - std_spatial_dB,
                    gain_moy_spatial_dB + std_spatial_dB,
                    color='steelblue', alpha=0.2,
                    label="Enveloppe d'ondulation spatiale (±1 std sur les distances)"
                )
                plt.plot(
                    f_values_ghz, gain_moy_spatial_dB,
                    color='steelblue', alpha=0.65, linewidth=1.0,
                    label="Gain moyenné en distance seule (par fréquence)"
                )
                plt.plot(
                    f_values_ghz, gain_double_lisse_dB,
                    color='crimson', linewidth=2.4,
                    label=f"Gain Double Balayage (Distance + Lissage {largeur_lissage_mhz:.0f} MHz / {nb_pts_lissage} pts)"
                )
                plt.plot(
                    f_values_ghz, G_univ_lisse_dB,
                    color='darkgreen', linestyle='--', linewidth=1.8,
                    label="Gain Universel G(f,d) (Démodulation cohérente 2D)"
                )
                plt.title(f"Mode Double Balayage ({distances_mm.min():.1f}-{distances_mm.max():.1f} mm) : "
                          f"Gain du cornet de {f_values_ghz.min():.1f} à {f_values_ghz.max():.1f} GHz")
                courbe_pour_fft = gain_double_lisse_dB

            if afficher_gain_constructeur_sas573:
                tracer_courbe_constructeur_sas573(f_min_ghz, f_max_ghz)

            plt.xlabel("Fréquence (GHz)")
            plt.ylabel("Gain (dBi)")
            plt.grid(True, which="both", linestyle="--", alpha=0.7)
            plt.legend(loc="best", fontsize=8.5)
            plt.tight_layout()
            plt.show()

            # Tracé graphique 2 : FFT du gain lissé
            if afficher_fft_apres_lissage:
                dist_fft_m, amplitude_fft = calculer_fft_gain_lisse(f_values_ghz, courbe_pour_fft)
                plt.figure(figsize=(11, 4))
                plt.plot(dist_fft_m * 1e3, amplitude_fft, color='purple', linewidth=1.6,
                         label=f"Spectre spatial de la courbe '{MODE_MESURE}'")
                if L_int_mm > 1.0:
                    plt.axvline(L_int_mm, color='darkorange', linestyle=':', linewidth=1.8,
                                label=f"Longueur interne estimée L_int (~{L_int_mm:.1f} mm)")
                plt.axvline(h_eff_moy_m * 1e3, color='black', linestyle='--', linewidth=1.5,
                            label=f"Distance plaque H_eff (~{h_eff_moy_m*1e3:.1f} mm)")
                plt.title(f"Transformée de Fourier (FFT) du gain ({MODE_MESURE}) - Identification des cavités")
                plt.xlabel("Distance optique d'écho L = c / (2 * Delta_f) (mm)")
                plt.ylabel("Amplitude spectrale (linéaire)")
                plt.xlim(0, max(500.0, h_eff_moy_m * 1e3 * 1.5))
                plt.grid(True, linestyle="--", alpha=0.7)
                plt.legend(loc="best")
                plt.tight_layout()
                plt.show()

    else:
        raise ValueError("MODE_MESURE doit être 'simple_distance', 'simple_frequence', 'double' ou 'universel'.")