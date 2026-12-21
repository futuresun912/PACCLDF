function run_dependency_study(dataDir,syntheticDir,outDir,policies)
%RUN_DEPENDENCY_STUDY Paired runs of the classic and adaptive policies.
%   run_dependency_study('data','synthetic','runs')
%   run_dependency_study('data','synthetic','runs',{'adaptive'})
% One complete policy has 260 real and 104 synthetic outer folds.
if nargin<4, policies = {'classic','adaptive'}; end
ds = paccldf_datasets();
names = {'data40-10','data80-10','data120-20','data160-20','data400-60','data800-60'};
draws = [1009 2027 4093 8191];
splits = [17 17 113 179];
prepare_synthetic(syntheticDir,draws);
for i=1:numel(policies)
    policy = validatestring(policies{i},{'adaptive','classic'});
    dest = fullfile(outDir,policy);
    if exist(dest,'dir')
        error('PACCLDF:ExistingRun','Choose a new directory for %s.',dest);
    end
    for seed = [17 41 73 113 179]
        batch(dataDir,fullfile(dest,'real'),ds.names,seed,policy);
    end
    for j=1:numel(draws)
        batch(fullfile(syntheticDir,num2str(draws(j))), ...
            fullfile(dest,sprintf('replica%d',draws(j))),names,splits(j),policy);
    end
end
end

function batch(src,dest,names,seed,policy)
for j=1:numel(names)
    benchmark_sparse(src,dest,names{j},seed,[],'regularized',policy);
end
s = summarize_sparse(dest,seed);
assert(numel(s.names)==numel(names) && all(s.maxRetained<=s.cap));
assert(strcmp(s.dependency,policy));
fprintf('%s, seed %d, %d/%d comparisons met\n',policy,seed, ...
    nnz(s.sparse>=s.target),numel(s.target));
end
