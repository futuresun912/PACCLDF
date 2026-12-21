function rows = grouped_paccldf(dataDir,outDir,name,seed,mode)
%GROUPED_PACCLDF Check generalization to unseen feature vectors.
%   rows = grouped_paccldf('data','grouped','genbase',1) evaluates the same
%   models and metrics as benchmark_paccldf, holding exact duplicates in
%   the same outer fold. No labels are used in constructing these folds.
%   The seed defaults to 1. Pass one dataset name from paccldf_datasets.
%   The output columns match benchmark_paccldf. The CSV reports unweighted
%   means and sample SDs across folds. This split differs from Table 5.
%   Pass 'sparse' as a fifth argument for the sparse benchmark policy.
%   Use separate output directories for the different modes.
if nargin < 5, mode = 'enhanced'; end
mode = validatestring(mode,{'enhanced','sparse'});
if nargin < 4 || isempty(seed), seed = 1; end
ds = paccldf_datasets();
i = find(strcmpi(name,ds.names));
assert(isscalar(i),'Supply a single benchmark dataset name.');
name = ds.names{i};
folds = ds.folds(i);
opts = struct('mode',mode);
if strcmp(mode,'sparse')
    opts = sparse_policy(name,folds);
end
source = load(fullfile(dataDir,[name '.mat']),'data','target');
X = full(double(source.data));
Y = double(source.target.');
clear source
n = size(X,1);
assert(n==ds.n(i) && isequal(size(Y),[n ds.labels(i)]), ...
    'Check the data and target dimensions for %s.',name);
assert(all(isfinite(X(:))) && all(Y(:)==0 | Y(:)==1), ...
    'Expected finite features and binary labels.');
if ~exist(outDir,'dir')
    [ok,msg] = mkdir(outDir);
    assert(ok,'%s',msg);
end

% Resolve equal group sizes with a seeded rank and equal loads with a
% seeded fold order. Greedy largest-first packing limits fold imbalance.
[~,~,group] = unique(X,'rows');
sizes = accumarray(group,1);
groups = numel(sizes);
assert(groups>=folds,'Too few distinct feature vectors for grouped CV.');
[~,priority] = sortrows([-sizes pacc_order(groups,seed)],[1 2]);
tieOrder = pacc_order(folds,seed);
loads = zeros(folds,1);
assignment = zeros(groups,1);
for j = 1:groups
    g = priority(j);
    [~,first] = min(loads(tieOrder));
    k = tieOrder(first);
    assignment(g) = k;
    loads(k) = loads(k)+sizes(g);
end
testFold = assignment(group);
order = pacc_order(n,seed);
rows = zeros(folds,13);
for k = 1:folds
    testIdx = order(testFold(order)==k);
    trainIdx = order(testFold(order)~=k);
    assert(isempty(intersect(group(testIdx),group(trainIdx))), ...
        'An identical feature vector crossed the train/test boundary.');
    t = tic;
    model = PACCLDF_train(X(trainIdx,:),Y(trainIdx,:),opts);
    trainSeconds = toc(t);
    t = tic;
    [pred,~,reference] = PACCLDF_predict(model,X(testIdx,:));
    predictSeconds = toc(t);
    calibration = model.calibration;
    sparsity = model.sparsity;
    clear model
    truth = logical(Y(testIdx,:));
    metrics = PACCLDF_metrics(truth,pred);
    referenceMetrics = PACCLDF_metrics(truth,reference);
    result = struct('name',name,'seed',seed,'fold',k,'folds',folds, ...
        'trainIdx',trainIdx,'testIdx',testIdx,'group',group,'truth',truth, ...
        'pred',logical(pred),'reference',logical(reference),'metrics',metrics, ...
        'referenceMetrics',referenceMetrics,'trainSeconds',trainSeconds, ...
        'predictSeconds',predictSeconds);
    result.calibration = calibration;
    result.mode = mode;
    result.sparsity = sparsity;
    if strcmp(mode,'sparse')
        assert(sparsity.maxFraction<=opts.maxFeatureFraction);
    end
    file = fullfile(outDir,sprintf('%s_group_%d_%d.mat',name,seed,k));
    save(file,'-struct','result','-v7');
    rows(k,:) = [i k numel(testIdx) trainSeconds predictSeconds metrics referenceMetrics];
    fprintf('%s grouped %d/%d | %s %.5f %.5f %.5f %.5f | reference %.5f %.5f %.5f %.5f\n', ...
        name,k,folds,mode,metrics,referenceMetrics);
end
path = fullfile(outDir,sprintf('grouped_%s_%d.csv',name,seed));
fid = fopen(path,'w');
assert(fid>=0,'Cannot open %s for writing.',path);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,seed,folds,instances,unique_feature_rows,largest_group,metric,' ...
             'reference_mean,reference_sd,%s_mean,%s_sd,delta_reference\n'],mode,mode);
for m = 1:4
    ref = rows(:,9+m);
    enhanced = rows(:,5+m);
    fprintf(fid,'%s,%d,%d,%d,%d,%d,%s,%.9f,%.9f,%.9f,%.9f,%.9f\n', ...
        name,seed,folds,n,groups,max(sizes),ds.metrics{m}, ...
        mean(ref),std(ref),mean(enhanced),std(enhanced),mean(enhanced-ref));
end
end
