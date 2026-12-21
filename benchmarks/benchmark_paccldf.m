function rows = benchmark_paccldf(dataDir,outDir,name,seed,fold)
%BENCHMARK_PACCLDF Evaluate both decoders on identical outer test folds.
%   Add the repository root and benchmarks/ to the MATLAB path.
%   benchmark_paccldf('data','runs') evaluates all 12 datasets with seed 1.
%   benchmark_paccldf('data','runs','scene',1,2) runs only fold 2 of Scene.
%   Input <name>.mat contains data (N x D) and binary target (L x N).
%   Each output row contains dataset index, fold, test size, train and
%   prediction times (seconds), then enhanced and reference metrics in
%   order [Exact-Match, Accuracy, Macro-F1, Micro-F1]. Times are shared.
%   Each MAT file contains the fold indices and predictions for auditing.
%   Use a fresh output directory when changing the model or input files.
if nargin < 3 || isempty(name), name = 'all'; end
if nargin < 4 || isempty(seed), seed = 1; end
if nargin < 5, fold = []; end
ds = paccldf_datasets();
if strcmpi(name,'all')
    datasets = 1:numel(ds.names);
else
    datasets = find(strcmpi(name,ds.names));
    assert(isscalar(datasets),'Unknown benchmark dataset.');
end
validateattributes(seed,{'numeric'},{'scalar','real','finite','integer','nonnegative'});
if ~isempty(fold)
    validateattributes(fold,{'numeric'},{'scalar','integer','positive','<=',min(ds.folds(datasets))});
end
if ~exist(outDir,'dir')
    [ok,msg] = mkdir(outDir);
    assert(ok,'%s',msg);
end
rows = zeros(0,13);
for i = datasets
    name = ds.names{i};
    source = load(fullfile(dataDir,[name '.mat']),'data','target');
    X = double(source.data);
    Y = double(source.target.');
    clear source
    n = size(X,1);
    assert(n==ds.n(i) && isequal(size(Y),[n ds.labels(i)]), ...
        'Check the data and target dimensions for %s.',name);
    assert(all(Y(:)==0 | Y(:)==1),'Nonbinary target matrix for %s.',name);
    % As in Weka testCV, distribute any remainder over the first folds.
    order = pacc_order(n,seed);
    folds = ds.folds(i);
    edges = (0:folds)*floor(n/folds) + min(0:folds,mod(n,folds));
    selected = 1:folds;
    if ~isempty(fold), selected = fold; end
    for k = selected
        range = edges(k)+1:edges(k+1);
        testIdx = order(range);
        trainIdx = order;
        trainIdx(range) = [];
        t = tic;
        model = PACCLDF_train(X(trainIdx,:),Y(trainIdx,:),struct('mode','enhanced'));
        trainSeconds = toc(t);
        t = tic;
        [pred,~,reference] = PACCLDF_predict(model,X(testIdx,:));
        predictSeconds = toc(t);
        calibration = model.calibration;
        clear model
        truth = logical(Y(testIdx,:));
        metrics = PACCLDF_metrics(truth,pred);
        referenceMetrics = PACCLDF_metrics(truth,reference);
        pred = logical(pred);
        reference = logical(reference);
        result = struct('name',name,'seed',seed,'fold',k,'folds',folds, ...
            'trainIdx',trainIdx,'testIdx',testIdx,'truth',truth,'pred',pred, ...
            'reference',reference,'metrics',metrics,'referenceMetrics',referenceMetrics, ...
            'trainSeconds',trainSeconds,'predictSeconds',predictSeconds);
        result.calibration = calibration;
        file = fullfile(outDir,sprintf('%s_%d_%d.mat',name,seed,k));
        save(file,'-struct','result','-v7');
        rows(end+1,:) = [i k numel(testIdx) trainSeconds predictSeconds metrics referenceMetrics]; %#ok<AGROW>
        fprintf('%s %d/%d | enhanced %.5f %.5f %.5f %.5f | reference %.5f %.5f %.5f %.5f | %.2fs\n', ...
            name,k,folds,metrics,referenceMetrics,trainSeconds+predictSeconds);
    end
    clear X Y
end
end
