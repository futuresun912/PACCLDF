function test_selection_runner()
%TEST_SELECTION_RUNNER Recompute predictions and reject tampered records.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder,'s')); %#ok<NASGU>
[data,Y,meta] = paccldf_synthetic('data40-10',1009);
target = Y.';
save(fullfile(folder,'data40-10.mat'),'data','target','meta','-v7');
benchmark_sparse(folder,folder,'data40-10',17);
s = summarize_sparse(folder,17);
assert(isequal(s.names,{'data40-10'}) && strcmp(s.selector,'regularized'));
assert(s.maxRetained<=.2 && all(isfinite(s.feasible(:))));
path = fullfile(folder,'data40-10_17_2.mat');
r = load(path);
for k=1:5
    bad = r;
    switch k
        case 1, bad.selector = 'forward';
        case 2, bad.budget(1) = bad.budget(1)+1;
        case 3, bad.feasibleMetrics(1) = bad.feasibleMetrics(1)+1;
        case 5, bad.dependency = 'classic';
        case 4, bad.nonemptyTraining = ~bad.nonemptyTraining;
    end
    save(path,'-struct','bad','-v7');
    caught = false;
    try
        summarize_sparse(folder,17);
    catch
        caught = true;
    end
    assert(caught,'Failed to reject a modified fold record.');
end
end
