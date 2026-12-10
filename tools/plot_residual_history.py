import re
import argparse
import numpy as np
import matplotlib.pyplot as plt

# ColorBrewer colors as in the SC26 tutorial figures, with one line style and marker per configuration
colors = ['#2c7bb6', '#e66101', '#984ea3', '#1a9641', '#d7191c', '#66c2a5', '#a6611a', '#e7298a']
line_styles = ['-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1)), (0, (1, 2)), (0, (3, 1, 1, 1)), (0, (5, 2))]
markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 9, 'axes.titlesize': 10, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'savefig.dpi': 600})

iteration_pattern = re.compile(r'^(GMRES|GMRES_IR) Iteration = (\d+) \((\d+)\).*= (\S+)$')
restart_pattern = re.compile(r'^(GMRES|GMRES_IR) restart: k = \d+ \((\d+)\)')
start_pattern = re.compile(r'^GMRES Residual at the start of restart cycle = .*= (\S+)$')
tolerance_pattern = re.compile(r'^Running GMRES_IR\(\d+\) with .*, tol = (\S+) and')

def parse_validation_file(file_path, restarts_only=False):
    # Relative residuals against completed iterations, for the reference GMRES and for GMRES_IR
    # With restarts_only, only the true residuals at the start of each restart cycle are kept
    reference_iterations = []
    reference_residuals = []
    solver_iterations = []
    solver_residuals = []
    tolerance = 0.0
    completed = 0
    with open(file_path) as file:
        for line in file:
            line = line.strip()
            iteration_match = iteration_pattern.match(line)
            restart_match = restart_pattern.match(line)
            start_match = start_pattern.match(line)
            tolerance_match = tolerance_pattern.match(line)
            is_restart_start = iteration_match and int(iteration_match.group(2)) == 0
            if iteration_match and (is_restart_start or not restarts_only):
                # The cycle index k is printed before the iteration counter is incremented
                completed = int(iteration_match.group(3))
                if int(iteration_match.group(2)) > 0:
                    completed = completed + 1
                if iteration_match.group(1) == 'GMRES':
                    reference_iterations.append(completed)
                    reference_residuals.append(float(iteration_match.group(4)))
                else:
                    solver_iterations.append(completed)
                    solver_residuals.append(float(iteration_match.group(4)))
            elif restart_match:
                completed = int(restart_match.group(2))
            elif start_match:
                # The reference GMRES prints no iteration-0 line, so its true residual comes from here
                reference_iterations.append(completed)
                reference_residuals.append(float(start_match.group(1)))
            elif tolerance_match:
                tolerance = float(tolerance_match.group(1))
    return reference_iterations, reference_residuals, solver_iterations, solver_residuals, tolerance

def set_fonts(fonts):
    # sans keeps the matplotlib default, stix and cm match serif paper fonts in text and math
    if fonts == 'stix':
        plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix'})
    elif fonts == 'cm':
        plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                             'axes.formatter.use_mathtext': True})

def plot_residual_histories(labels, file_paths, output_prefix, title=None, restarts_only=False, max_iteration=None,
                            color_indices=None):
    plt.figure(figsize=(3.5, 2.6))

    # Fixed indices keep the color, line style and marker of a configuration the same in every figure
    if color_indices is None:
        color_indices = list(range(len(labels)))

    all_histories = []
    for file_path in file_paths:
        all_histories.append(parse_validation_file(file_path, restarts_only))

    # Exact zeros cannot be drawn on a log axis, so they get a marker on the bottom edge
    smallest_positive = 1.0
    for history in all_histories:
        for residual in history[1] + history[3]:
            if residual > 0.0 and residual < smallest_positive:
                smallest_positive = residual
    zero_level = 10.0 ** (np.floor(np.log10(smallest_positive)) - 1)

    # Runs that stall would stretch the axis, so all curves end with the longest converged run or the reference
    last_iteration = all_histories[0][0][-1]
    for history in all_histories:
        if history[3][-1] <= history[4] and history[2][-1] > last_iteration:
            last_iteration = history[2][-1]
    # An explicit limit cuts long runs too, and their legend entry gives their final iteration count
    if max_iteration is not None:
        last_iteration = max_iteration

    zero_labelled = False
    for entry, label in enumerate(labels):
        solver_iterations = np.array(all_histories[entry][2])
        solver_residuals = np.array(all_histories[entry][3])
        if solver_residuals[-1] > all_histories[entry][4]:
            label = label + ' (stalled)'
        elif solver_iterations[-1] > last_iteration:
            label = label + f' ({solver_iterations[-1]} its.)'
        is_shown = solver_iterations <= last_iteration
        solver_iterations = solver_iterations[is_shown]
        solver_residuals = solver_residuals[is_shown]
        is_zero = solver_residuals == 0.0
        # Hollow markers keep overlapping curves visible, and long runs space them along the curve to avoid crowding
        mark_every = None
        if np.sum(~is_zero) > 40:
            mark_every = 0.04
        style = color_indices[entry]
        plt.semilogy(solver_iterations[~is_zero], solver_residuals[~is_zero], color=colors[style],
                     ls=line_styles[style], lw=1.2, marker=markers[style], markersize=4, markevery=mark_every,
                     markerfacecolor='none', markeredgewidth=0.8, label=label)
        if np.any(is_zero):
            zero_label = None
            if not zero_labelled:
                zero_label = 'exact zero'
                zero_labelled = True
            plt.semilogy(solver_iterations[is_zero], np.full(np.sum(is_zero), zero_level), ls='none',
                         color=colors[style], marker='v', markersize=5, label=zero_label)

    # The reference is drawn last so that curves converging like it do not hide it
    reference_iterations, reference_residuals = np.array(all_histories[0][0]), np.array(all_histories[0][1])
    is_shown = reference_iterations <= last_iteration
    reference_iterations = reference_iterations[is_shown]
    reference_residuals = reference_residuals[is_shown]
    plt.semilogy(reference_iterations, reference_residuals, color='black', ls=(0, (2, 2)), lw=0.9,
                 label='double (reference)')

    if zero_labelled:
        plt.ylim(bottom=zero_level / 2)
    plt.xlabel('Iterations')
    plt.ylabel('Relative residual')
    plt.grid(True, which='major', color='#cccccc', ls='--', lw=0.5)
    # The legend sits above the plot so that it never covers a curve, in one row if it fits
    legend_labels = plt.gca().get_legend_handles_labels()[1]
    legend_entries = len(legend_labels)
    longest_label = 0
    for legend_label in legend_labels:
        longest_label = max(longest_label, len(legend_label))
    legend_columns = 2
    if legend_entries <= 3:
        legend_columns = legend_entries
    # Labels longer than half the plot width need a single column
    if longest_label > 24:
        legend_columns = 1
    legend = plt.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode='expand', ncol=legend_columns,
                        borderaxespad=0.0, labelspacing=0.3, handlelength=2.0, edgecolor='#cccccc',
                        framealpha=1.0)
    if title is not None:
        # The title goes above the legend, whose height depends on its number of rows
        legend_rows = int(np.ceil(legend_entries / legend_columns))
        plt.title(title, pad=8 + 12 * legend_rows)

    plt.savefig(output_prefix + ".png", bbox_inches="tight")
    plt.savefig(output_prefix + ".pdf", bbox_inches="tight")
    plt.close()

    print(f'Graph saved to {output_prefix}.png and {output_prefix}.pdf')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot GMRES_IR residual histories from validation logs (valid_*.txt) of HPGMP_VERBOSE builds.')
    parser.add_argument('output_prefix', type=str, help='Path to the output graph files, without extension')
    parser.add_argument('-i', '--input', nargs=2, action='append', required=True, metavar=('LABEL', 'FILE'),
                        help='Label and validation log of one configuration (repeat for each)')
    parser.add_argument('--title', type=str, default=None, help='Title above the graph (none by default)')
    parser.add_argument('--fonts', choices=['sans', 'stix', 'cm'], default='sans',
                        help='Font family for text and math (default: sans)')
    parser.add_argument('--restarts-only', action='store_true',
                        help='Plot only the true residuals at the start of each restart cycle (for long runs)')
    parser.add_argument('--max-iteration', type=int, default=None,
                        help='Last iteration shown (default: the end of the longest converged run or the reference)')

    args = parser.parse_args()
    set_fonts(args.fonts)

    labels = []
    file_paths = []
    for label, file_path in args.input:
        labels.append(label)
        file_paths.append(file_path)

    plot_residual_histories(labels, file_paths, args.output_prefix, args.title, args.restarts_only, args.max_iteration)
