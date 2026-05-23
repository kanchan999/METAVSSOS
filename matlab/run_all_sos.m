function run_all_sos(opts)
% RUN_ALL_SOS  Run WCSM, PSSM, and moment-SOS on all seven benchmark problems.
%
%   run_all_sos()         use default options
%   run_all_sos(opts)     opts.verbose (default true)
%                         opts.problems (default {'p1',...,'p7'})
%                         opts.algorithms (default {'wcsm','pssm','moment_sos'})
%
%   Results are saved to ../results/<algo>_<problem>.csv and timings
%   are written to ../results/timings_sos.csv with the schema
%       algorithm, problem, n_points, seconds.

    if nargin < 1, opts = struct(); end
    if ~isfield(opts, 'verbose'),    opts.verbose = true;            end
    if ~isfield(opts, 'problems'), ...
            opts.problems = {'p1','p2','p3','p4','p5','p6','p7','p8'};  end
    if ~isfield(opts, 'algorithms'), ...
            opts.algorithms = {'wcsm', 'pssm', 'moment_sos'};      end

    % --------------------------------------------------------------------
    % Resolve paths so we can be run from any working directory.
    % --------------------------------------------------------------------
    here = fileparts(mfilename('fullpath'));
    addpath(fullfile(here, 'problems'));
    addpath(fullfile(here, 'algorithms'));
    addpath(fullfile(here, 'utils'));

    results_dir = fullfile(here, '..', 'results');
    if ~exist(results_dir, 'dir'), mkdir(results_dir); end
    timings_file = fullfile(results_dir, 'timings_sos.csv');
    fid = fopen(timings_file, 'w');
    fprintf(fid, 'algorithm,problem,n_points,seconds\n');

    % --------------------------------------------------------------------
    % Sanity check that YALMIP + MOSEK are available.
    % --------------------------------------------------------------------
    try
        x = sdpvar(1, 1);
        sol = optimize(x >= 0, x, sdpsettings('solver', 'mosek', ...
                                              'verbose', 0));
        assert(sol.problem == 0, 'MOSEK is not solving; check installation.');
    catch ME
        error('Setup check failed: %s', ME.message);
    end

    % --------------------------------------------------------------------
    % Loop over (algorithm, problem) pairs.
    % --------------------------------------------------------------------
    for a_idx = 1:numel(opts.algorithms)
        algo = opts.algorithms{a_idx};
        for p_idx = 1:numel(opts.problems)
            pname = opts.problems{p_idx};
            prob = feval(pname);
            if opts.verbose
                fprintf('\n=== %s on %s ===\n', upper(algo), prob.name);
            end

            sub_opts = struct('verbose', opts.verbose);

            t0 = tic;
            try
                switch algo
                    case 'wcsm'
                        front = wcsm(prob, sub_opts);
                    case 'pssm'
                        front = pssm(prob, sub_opts);
                    case 'moment_sos'
                        front = moment_sos(prob, sub_opts);
                    otherwise
                        error('Unknown algorithm: %s', algo);
                end
            catch ME
                warning('Algorithm %s on %s failed: %s', algo, prob.name, ...
                        ME.message);
                front = zeros(0, prob.k);
            end
            elapsed = toc(t0);

            fprintf(fid, '%s,%s,%d,%.4f\n', ...
                    algo, prob.name, size(front, 1), elapsed);
        end
    end

    fclose(fid);
    fprintf('\nAll SOS runs complete.  Timings: %s\n', timings_file);
end
