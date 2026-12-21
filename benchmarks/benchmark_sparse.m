function info = benchmark_sparse(dataDir,outDir,name,seed,fold,selector,dependency)
%BENCHMARK_SPARSE Evaluate one dataset and record actual label-local supports.
%   benchmark_sparse('data','runs','emotions',17) runs all five folds.
%   benchmark_sparse('synthetic/1009','runs/1009','data400-60',17,1)
%   evaluates a single fold. Use a separate directory for each data version.
%   Pass [] and a sixth argument for an alternative feature selector.
%   Argument seven selects adaptive (default) or classic for V2/V3.
%   Keep each selector in a separate output directory. Saved "reference"
%   denotes the uncensored MAP on this fit, not the standalone reference.
%   The outer split seed defaults to 17, as in summarize_sparse.
%   Input files store data (N x D) and target (L x N). Synthetic generator
%   metadata are used only to identify runs, never as model inputs.
%   Output columns: dataset index, fold, test size, fit and prediction times,
%   four sparse metrics, four reference metrics, mean, maximum and union
%   fractions of original input columns used by the label-local predictors.
if nargin < 4 || isempty(seed), seed = 17; end
if nargin < 5, fold = []; end
if nargin < 6, selector = 'regularized'; end
if nargin < 7, dependency = 'adaptive'; end
ds = paccldf_datasets();
synthetic = {'data40-10','data80-10','data120-20','data160-20','data400-60','data800-60'};
names = [ds.names synthetic];
i = find(strcmpi(name,names));
assert(isscalar(i),'Supply a single benchmark dataset name.');
name = names{i};
nRows = [ds.n 500 500 1000 1000 2000 2000];
nCols = [72 294 103 260 1185 1449 1001 1004 944 500 1836 499 40 80 120 160 400 800];
nLabels = [ds.labels 10 10 20 20 60 60];
foldCounts = [ds.folds 5 5 5 5 3 3];
folds = foldCounts(i);
validateattributes(seed,{'numeric'},{'scalar','real','finite','integer','nonnegative','<',2^48});
if isempty(fold)
    selected = 1:folds;
else
    validateattributes(fold,{'numeric'},{'scalar','integer','positive','<=',folds});
    selected = double(fold);
end

opts = sparse_policy(name,folds);
opts.selector = validatestring(selector,{'regularized','backward','forward','screen'});
opts.dependency = validatestring(dependency,{'adaptive','classic'});
cap = opts.maxFeatureFraction;
source = load(fullfile(dataDir,[name '.mat']));
X = double(source.data);
Y = double(source.target.');
[n,d] = size(X);
L = nLabels(i);
assert(n==nRows(i) && d==nCols(i) && isequal(size(Y),[n L]), ...
    'Check the data and target dimensions for %s.',name);
assert(all(isfinite(X(:))) && all(Y(:)==0 | Y(:)==1),'Invalid input matrices.');
generatorSeed = [];
reconstructed = false;
if isfield(source,'meta')
    if isfield(source.meta,'seed'), generatorSeed = source.meta.seed; end
    if isfield(source.meta,'reconstructed'), reconstructed = source.meta.reconstructed; end
end
clear source
if ~exist(outDir,'dir')
    [ok,msg] = mkdir(outDir);
    assert(ok,'%s',msg);
end
order = pacc_order(n,seed);
edges = (0:folds)*floor(n/folds) + min(0:folds,mod(n,folds));
info = zeros(numel(selected),16);
for row = 1:numel(selected)
    k = selected(row);
    test = edges(k)+1:edges(k+1);
    testIdx = order(test);
    trainIdx = order;
    trainIdx(test) = [];
    t = tic;
    model = PACCLDF_train(X(trainIdx,:),Y(trainIdx,:),opts);
    trainSeconds = toc(t);
    t = tic;
    [pred,~,reference] = PACCLDF_predict(model,X(testIdx,:));
    predictSeconds = toc(t);
    truth = logical(Y(testIdx,:));
    metrics = PACCLDF_metrics(truth,pred);
    referenceMetrics = PACCLDF_metrics(truth,reference);
    r = struct('name',name,'seed',seed,'fold',k,'folds',folds, ...
        'trainIdx',trainIdx,'testIdx',testIdx,'truth',truth,'pred',logical(pred), ...
        'reference',logical(reference),'metrics',metrics,'referenceMetrics',referenceMetrics, ...
        'trainSeconds',trainSeconds,'predictSeconds',predictSeconds, ...
        'generatorSeed',generatorSeed,'reconstructed',reconstructed, ...
        'dimension',d,'maxFeatureFraction',cap,'largeScale',opts.largeScale);
    r.calibration = model.calibration;
    r.selector = opts.selector;
    r.dependency = opts.dependency;
    r.regionParents = {};
    if isfield(model,'region'), r.regionParents = model.region.parents; end
    % Separately evaluate a diagnostic decoder. Its predictions never
    % replace either of the two primary prediction matrices.
    r.nonemptyTraining = model.nonempty;
    if model.nonempty && any(~any(reference,2))
        missed = ~any(reference,2);
        r.feasible = logical(reference);
        [~,~,~,alt] = PACCLDF_predict(model,X(testIdx(missed),:));
        r.feasible(missed,:) = alt;
    else
        r.feasible = logical(reference);
    end
    r.feasibleMetrics = PACCLDF_metrics(truth,r.feasible);
    r.features = model.features;
    r.logitFeatures = model.logitFeatures;
    r.budget = model.budget(:).';
    r.parents = model.parents;
    clear model
    assert(iscell(r.features) && numel(r.features)==L && ...
        iscell(r.logitFeatures) && numel(r.logitFeatures)==L && ...
        numel(r.budget)==L && all(isfinite(r.budget) & r.budget>=0 & ...
        r.budget<=d & floor(r.budget)==r.budget),'Invalid feature budget.');
    used = false(1,d);
    for j = 1:L
        f = r.features{j};
        assert(numel(unique(f))==numel(f) && all(f(:)>=1 & f(:)<=d & f(:)==floor(f(:))), ...
            'Invalid feature indices for label %d.',j);
        assert(all(ismember(r.logitFeatures{j},f)), ...
            'The reported feature support omits logistic predictors for label %d.',j);
        used(f) = true;
    end
    r.featureCount = reshape(cellfun(@numel,r.features),1,[]);
    r.featureCap = max(1,floor(cap*d));
    assert(all(r.featureCount<=min(r.featureCap,r.budget)), ...
        'Support exceeds the MLIG budget or the external feature cap.');
    r.meanRetained = mean(r.featureCount)/d;
    r.maxRetained = max(r.featureCount)/d;
    r.unionRetained = nnz(used)/d;
    file = fullfile(outDir,sprintf('%s_%d_%d.mat',name,seed,k));
    save(file,'-struct','r','-v7');
    info(row,:) = [i k numel(testIdx) trainSeconds predictSeconds metrics referenceMetrics ...
        r.meanRetained r.maxRetained r.unionRetained];
    fprintf(['%s %d/%d | sparse %.5f %.5f %.5f %.5f | reference %.5f %.5f %.5f %.5f' ...
        ' | retained mean %.4f max %.4f union %.4f | %.2fs\n'], ...
        name,k,folds,metrics,referenceMetrics,info(row,14:16),trainSeconds+predictSeconds);
end
end
