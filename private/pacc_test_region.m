function pacc_test_region()
% Check the regional graph on equal-scale features with noisy memberships.
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(712,'twister');
n = 180;
group = mod((1:n)',6)+1;
X = .7*randn(6,36);
X = X(group,:)+.7*randn(n,36);
Y = group==(1:6);
Y(1:7:end,2) = 1;
opts = struct('maxFeatureFraction',.20,'maxParents',2,'mode','sparse');
m = PACCLDF_train(X,Y,opts);
assert(strcmp(m.options.dependency,'adaptive') && isfield(m,'region'));
edges = cellfun(@numel,m.region.parents);
assert(all(edges<=2) && sum(edges)<6);
[~,a] = pacc_prototype_scores(m.local.prototype,X,true);
[~,channels] = pacc_channels(m,X);
assert(numel(channels)==4 && max(abs(sum(channels{4},2)-1))<1e-10);
for j=1:6
    f = m.features{j};
    assert(numel(f)<=min(m.budget(j),floor(.2*size(X,2))));
    assert(isequal(m.local.prototype{j}.f,f));
    other = setdiff(1:size(X,2),f);
    Z = X;
    Z(:,other) = 100;
    [~,b] = pacc_prototype_scores(m.local.prototype,Z,true);
    assert(isequal(a(:,j),b(:,j)));
end
[p,~,map] = PACCLDF_predict(m,X);
assert(isequal(p(9,:),PACCLDF_predict(m,X(9,:))));
opts.mode = 'direct';
d = PACCLDF_train(X,Y,opts);
assert(isequal(map,PACCLDF_predict(d,X)));
opts.mode = 'sparse';
opts.dependency = 'classic';
c = PACCLDF_train(X,Y,opts);
assert(~isfield(c,'region') && ~isfield(c,'lift'));
end
