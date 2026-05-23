function save_front(algo, prob_name, front)
% SAVE_FRONT  Persist a Pareto front to results/<algo>_<problem>.csv.
%
%   The CSV has no header; each row is one point in objective space.
%   This format is read by the Python analysis pipeline in
%   python/compute_metrics.py.

    here = fileparts(mfilename('fullpath'));
    results_dir = fullfile(here, '..', '..', 'results');
    if ~exist(results_dir, 'dir')
        mkdir(results_dir);
    end
    filename = fullfile(results_dir, sprintf('%s_%s.csv', algo, prob_name));
    writematrix(front, filename);
    fprintf('  wrote %s  (%d points)\n', filename, size(front, 1));
end
