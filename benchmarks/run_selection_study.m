function run_selection_study(dataDir,syntheticDir,outDir,policies)
%RUN_SELECTION_STUDY Refit paired V2 and V3 across four splits and three draws.
%   run_selection_study('data','synthetic','runs')
%   run_selection_study('data','synthetic','runs',{'regularized'})
%   Use new directories when changing source data or model settings.
%   Each comparison uses the same outer permutation for every policy.
if nargin<4, policies = {'forward','regularized'}; end
prepare_synthetic(syntheticDir,[1009 2027 4093]);
ds = paccldf_datasets();
names = {'data40-10','data80-10','data120-20','data160-20','data400-60','data800-60'};
for i=1:numel(policies)
    policy = validatestring(policies{i},{'regularized','backward','forward','screen'});
    dest = fullfile(outDir,policy);
    if exist(dest,'dir')
        error('PACCLDF:ExistingRun','Choose a new directory for %s.',dest);
    end
    for seed = [17 41 73 113]
        batch(dataDir,fullfile(dest,'real'),ds.names,seed,policy);
    end
    for g = [1009 2027 4093]
        seed = 17;
        if g==4093, seed = 113; end
        batch(fullfile(syntheticDir,num2str(g)), ...
            fullfile(dest,sprintf('replica%d',g)),names,seed,policy);
    end
end
end

function batch(src,dest,names,seed,policy)
for j=1:numel(names)
    benchmark_sparse(src,dest,names{j},seed,[],policy,'classic');
end
s = summarize_sparse(dest,seed);
assert(numel(s.names)==numel(names) && all(s.maxRetained<=s.cap));
fprintf('%s, seed %d, %d/%d comparisons met\n',policy,seed, ...
    nnz(s.sparse>=s.target),numel(s.target));
end
