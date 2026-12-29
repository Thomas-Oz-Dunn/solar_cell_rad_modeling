import pandas as pd
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit
from textwrap import wrap

from rosci.utils import diffusion_length_fluence
from rosci.plotting import plot_spectral_eqe

# TODO-TD: scale diffusion lengths to m instead of um

# SR NIEL M.J. Boschini, P.G. Rancoita and M. Tacconi (2014), SR-NIEL–7 Calculator: Screened Relativistic (SR) Treatment for NIEL Dose, Nuclear and Electronic Stopping Power Calculator (version 11.1); website https://www.sr-niel.org/ accessed on [year, month ].

# TODO-TD: add/drop 0 DDD cases
# GaAs,electron,1.,0.,1E-16, 1.3E-8, 2.,4.8e16,1.32,8.0,0.15
# GaAs,electron,3.,0.,1E-16, 1.3E-8, 2.,4.8e16,1.32,8.0,0.15

# TODO-TD: should we do this in logspace?

# TODO-TD: Spectral EQE plots?

def fit_diffusion_length_fluence(
    fluences, 
    diffusion_lengths,
    p0=None, # TODO-TD: use kwargs and unpack
    log_space=True,
    max_n_steps=1e12,
):
    """

    Returns 
    -------
    popt

    perr
    """
    if p0 is None:
        p0 = [1e4, 1e-16]

    if log_space:
        def model(fluence, L_0, K_L):
            return np.log10(diffusion_length_fluence(fluence, L_0, K_L))

        ydata = np.log10(diffusion_lengths)
    else:
        model = diffusion_length_fluence
        ydata = diffusion_lengths

    popt, pcov = curve_fit(
        model,
        fluences,
        ydata,
        p0=p0,
        bounds=([0, 0], [np.inf, np.inf]), # Both Positive
        max_nfev=max_n_steps,
    )
    perr = np.sqrt(np.diag(pcov))
    return popt, perr


def linear_log_log_fit(x, y):
    # Linear fit in log space

    logy = np.log10(y)
    results = np.polyfit(
        np.log10(x), 
        logy, 
        1,
        full=True,
    )
    slope, intercept = results[0]
    # Residual or Sum of Square Error (SSE)
    SSE = results[1][0]

    # Determining the Sum of Square Total (SST)
    # the squared differences between the observed dependent variable and its mean
    diffs = logy - logy.mean()
    square_diff = diffs ** 2
    SST = square_diff.sum()

    R2 = 1 - SSE/SST 
    return slope, intercept, R2

# TODO-TD: add flags for loglog vs linlin plotting
def main():
    parser = argparse.ArgumentParser(
        prog='Salzberger2018 data explorer',
        description='Plot data from paper',
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='./data/SalzbergerEtal2018.csv'
    )
    parser.add_argument(
        '--sr-niel-path',
        type=str,
        default='./data/SRNIEL_TABLE.csv'
    )
    parser.add_argument(
        '--proc-path',
        type=str,
        default='./processing/'
    )
    parser.add_argument(
        '--log-scale',
        action='store_true',
    )
    args = parser.parse_args()

    proc_path = Path(args.proc_path)
    proc_path.mkdir(parents=True, exist_ok=True)

    log_scale = args.log_scale

    COLORS = {
        'electron': "#1f26b4",
        'proton': "#d60303"
    }
    MeV_MARKERS = {1: 'o', 3: 's', 10: 'd'}  # by energy (MeV)

    df = pd.read_csv(args.data_path)
    df.columns = [c.strip() for c in df.columns]

    # TODO-TD: logger instead of prints
    print("Rows:", len(df))
    print("Materials:", sorted(df['material'].unique()))
    print("Particle types:", sorted(df['particle type'].unique()))
    print("Energies (MeV):", sorted(df['energy (MeV)'].unique()))

    dfNIEL = pd.read_csv(args.sr_niel_path)
    dfNIEL.columns = [c.strip() for c in dfNIEL.columns]

    df2 = df.merge(
        dfNIEL, 
        on=['material', 'particle type', 'energy (MeV)'], 
        how='left',
    )
    df2['DDD'] = df2['fluence (e/cm^2)'].astype(float) * df2['NIEL (MeV cm^2/g)'].astype(float) 

    def plot_grouped(
        ax, 
        x_col,
        y_col,
        plot_line=False,
        do_lin_fit=False,
        do_model_fit=False,
    ):
        """
        Combine same plot technique
        """
        for ptype in df2['particle type'].unique():
            sub_df = df2[df2['particle type'] == ptype]
            for energy in sorted(sub_df['energy (MeV)'].unique()):
                sub_e = sub_df[sub_df['energy (MeV)'] == energy]
                for material in sub_e['material'].unique():
                    sub2df = sub_e[sub_e['material'] == material].sort_values(x_col)
                    # TODO-TD: use kwargs
                    if plot_line:
                        ax.plot(
                            sub2df[x_col],
                            sub2df[y_col],
                            marker=MeV_MARKERS.get(energy, 'o'),
                            color=COLORS.get(ptype, 'gray'),
                            label=f"{energy} MeV {ptype}",
                        )
                    else:
                        ax.scatter(
                            sub2df[x_col],
                            sub2df[y_col],
                            marker=MeV_MARKERS.get(energy, 'o'),
                            color=COLORS.get(ptype, 'gray'),
                            label=f"{energy} MeV {ptype}",
                        )
                        
                    if do_model_fit and len(sub2df[x_col]) >= 2:
                        # For each particle energy
                        if ptype == 'electron':
                            popt, perr = fit_diffusion_length_fluence(
                                sub2df[x_col], 
                                sub2df[y_col],
                                p0=[10, 1e-20],
                            )
                        else:
                            popt, perr = fit_diffusion_length_fluence(
                                sub2df[x_col], 
                                sub2df[y_col],
                            )

                        y_fit_2 = diffusion_length_fluence(
                            sub2df[x_col], 
                            popt[0], 
                            popt[1],
                        )
                        ax.plot(
                            sub2df[x_col],
                            y_fit_2,
                            color=COLORS.get(ptype, 'gray'),
                            ls='--',
                            alpha=0.8,
                            label=f'1/L^2 fit L_0={popt[0]:0.4g} K_L={popt[1]:0.4g} perr={perr[0]:0.4g} {perr[1]:0.4g}'
                        )

        x = df2[x_col]
        y = df2[y_col]
        if do_lin_fit and len(x) >= 2:

            # L_0 sqrt(1 / (1 +- L_0^2 K_L phi))?

            # mask out any NaNs before fitting
            mask = ~(np.isnan(x) | np.isnan(y))
            if mask.sum() >= 2:
                slope, intercept, R2 = linear_log_log_fit(x[mask], y[mask])
                x_fit = np.linspace(
                    np.log10(x[mask]).min(), 
                    np.log10(x[mask]).max(), 
                    100,
                )
                y_fit = slope * x_fit + intercept
                equa = f'log10({y_col}) = {slope:0.4g} * log10({x_col}) + {intercept:0.4g} (R^2 = {R2:0.4g})'
                wrapped = '\n'.join(wrap(equa, 20))
                ax.plot(
                    10 ** (x_fit), 
                    10 ** (y_fit),
                    color='k',
                    ls='--',
                    linewidth=1,
                    alpha=0.8,
                    label=wrapped,
                )
        ax.legend()

    f1, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6))
    a1.grid(ls='--', which='both')
    plot_grouped(a1, 'fluence (e/cm^2)', 'L_n', True, do_model_fit=False)
    a1.set_xlabel('Fluence $(n/{cm}^{2})$')
    a1.set_ylabel('${L}_{n}$ (um)')
    a1.set_xscale('log')
    if log_scale:
        a1.set_yscale('log')
    plt.tight_layout()

    a2.grid(ls='--', which='both')
    plot_grouped(a2, 'DDD', 'L_n', do_lin_fit=False, do_model_fit=True)
    a2.set_xlabel('DDD (MeV/g)')
    a2.set_xscale('log')
    if log_scale:
        a2.set_yscale('log')
    f1.suptitle('${L}_{n}$ vs Fluence & DDD in GaAs')

    plt.tight_layout()

    f1.savefig(proc_path / 'L_n_fluence_DDD.png')
    plt.close(f1)

    f2, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6))
    a1.grid(ls='--', which='both')
    plot_grouped(a1, 'fluence (e/cm^2)', 'L_p', True)
    a1.set_xlabel('Fluence $(n/{cm}^{2})$')
    a1.set_xscale('log')
    if log_scale:
        a1.set_yscale('log')
    a1.set_ylabel('${L}_{p}$ (um)')
    plt.tight_layout()

    a2.set_xlabel('DDD (MeV/g)')
    a2.set_xscale('log')
    if log_scale:
        a2.set_yscale('log')
    a2.grid(ls='--', which='both')
    plot_grouped(a2, 'DDD', 'L_p')
    f2.suptitle('${L}_{p}$ vs Fluence & DDD in GaAs')
    plt.tight_layout()
    f2.savefig(proc_path / 'L_p_fluence_DDD.png')
    plt.close(f2)

    def I02_DDD_model(I_02_0, DDD, DDD_0):
        return I_02_0 * (1 + DDD/DDD_0)

    f3, a1 = plt.subplots(1, 1, figsize=(6, 6))
    a1.set_xlabel('DDD (MeV/g)')
    a1.set_ylabel('${I}_{02}$ $(mA/{cm}^{2})$')
    a1.set_xscale('log')
    a1.set_yscale('log')
    a1.grid(ls='--', which='both')
    plot_grouped(a1, 'DDD', 'I_02', True)
    a1.set_title('${I}_{02}$ vs DDD in GaAs')
    f3.savefig(proc_path / 'I02_DDD.png')
    plt.close(f3)

    f_eqe, a_eqe = plt.subplots(1, 1, figsize=(6, 6))

    # Excess carriers Δn ≈ 1e14 cm⁻³ (1e20 m⁻³), 
    # τ_eff ≈ 10 ns (1e-8 s)
    thickness1 = 2e-3
    recomb_rate_SI = 1e20 / 1e-8  # 1e28 m^-3 s^-1
    a_eqe = plot_spectral_eqe(
        thickness1, 
        recomb_rate_SI, 
        'InP',
        a_eqe,
    )
    thickness2 = 2e-2
    a_eqe = plot_spectral_eqe(
        thickness2, 
        recomb_rate_SI, 
        'InP',
        a_eqe,
    )
    thickness2 = 2e-1
    a_eqe = plot_spectral_eqe(
        thickness2, 
        recomb_rate_SI, 
        'InP',
        a_eqe,
    )
    a_eqe.legend()
    f_eqe.savefig(proc_path / 'InP_EQE.png')

    # TODO-TD: GaAs absorption coefficient needed, but plot spectral

    print(f'Plots can be found in {proc_path}')

if __name__ == '__main__':
    main()