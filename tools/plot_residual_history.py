import re
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Okabe-Ito colours, colour-blind safe
colors = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9']
markers = ['o', 's', '^', 'D', '>', '<']
plt.rcParams.update({'font.size': 8})

iteration_pattern = re.compile(r'^(GMRES|GMRES_IR) Iteration = (\d+) \((\d+)\).*= (\S+)$')
restart_pattern = re.compile(r'^(GMRES|GMRES_IR) restart: k = \d+ \((\d+)\)')
start_pattern = re.compile(r'^GMRES Residual at the start of restart cycle = .*= (\S+)$')

def parse_validation_file(file_path):
    # Relative residuals against completed iterations, for the reference GMRES and for GMRES_IR
    reference_iterations = []
    reference_residuals = []
    solver_iterations = []
    solver_residuals = []
    completed = 0
    with open(file_path) as file:
        for line in file:
            line = line.strip()
            iteration_match = iteration_pattern.match(line)
            restart_match = restart_pattern.match(line)
            start_match = start_pattern.match(line)
            if iteration_match:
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
    return reference_iterations, reference_residuals, solver_iterations, solver_residuals

def plot_residual_histories(labels, file_paths, output_prefix):
    plt.figure(figsize=(3.5, 2.4))

    all_histories = []
    for file_path in file_paths:
        all_histories.append(parse_validation_file(file_path))

    # Exact zeros cannot be drawn on a log axis, so they get a marker on the bottom edge
    smallest_positive = 1.0
    for history in all_histories:
        for residual in history[1] + history[3]:
            if residual > 0.0 and residual < smallest_positive:
                smallest_positive = residual
    zero_level = 10.0 ** (np.floor(np.log10(smallest_positive)) - 1)

    reference_iterations, reference_residuals = all_histories[0][0], all_histories[0][1]
    plt.semilogy(reference_iterations, reference_residuals, color='black', ls='--', label='double (reference)')

    zero_labelled = False
    for entry, label in enumerate(labels):
        solver_iterations = np.array(all_histories[entry][2])
        solver_residuals = np.array(all_histories[entry][3])
        is_zero = solver_residuals == 0.0
        plt.semilogy(solver_iterations[~is_zero], solver_residuals[~is_zero], color=colors[entry],
                     marker=markers[entry], markersize=3, label=label)
        if np.any(is_zero):
            zero_label = None
            if not zero_labelled:
                zero_label = 'exact zero'
                zero_labelled = True
            plt.semilogy(solver_iterations[is_zero], np.full(np.sum(is_zero), zero_level), ls='none',
                         color=colors[entry], marker='v', markersize=5, label=zero_label)

    plt.ylim(bottom=zero_level / 2)
    plt.xlabel('Iterations')
    plt.ylabel('Relative residual')
    plt.grid(True, which='major', alpha=0.3)
    plt.legend(fontsize='small', labelspacing=0.3)

    plt.savefig(output_prefix + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(output_prefix + ".pdf", bbox_inches="tight")
    plt.close()

    print(f'Graph saved to {output_prefix}.png and {output_prefix}.pdf')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot GMRES_IR residual histories from validation logs (valid_*.txt) of HPGMP_VERBOSE builds.')
    parser.add_argument('output_prefix', type=str, help='Path to the output graph files, without extension')
    parser.add_argument('-i', '--input', nargs=2, action='append', required=True, metavar=('LABEL', 'FILE'),
                        help='Label and validation log of one configuration (repeat for each)')

    args = parser.parse_args()

    labels = []
    file_paths = []
    for label, file_path in args.input:
        labels.append(label)
        file_paths.append(file_path)

    plot_residual_histories(labels, file_paths, args.output_prefix)
