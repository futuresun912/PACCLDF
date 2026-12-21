function [map,channels,nonempty] = pacc_channels(m,X)
[base,coef] = pacc_logits(m.node,X);
if nargout>2
    [map,post,nonempty] = pacc_infer(m.parents,base,coef);
else
    [map,post] = pacc_infer(m.parents,base,coef);
end
channels = {post};
if strcmp(m.options.mode,'reference') || ~isfield(m,'sets'), return; end
if strcmp(m.options.mode,'sparse')
    [channels{2},channels{3}] = pacc_sparse_scores(m.local,X,m.features);
    if isfield(m.local,'prototype')
        if isfield(m,'region')
            [channels{3},s] = pacc_prototype_scores(m.local.prototype,X,true);
            [z,w] = pacc_logits(m.region.node,asinh(s));
            [~,channels{4}] = pacc_singleton(m.region.parents,z,w);
        else
            channels{3} = pacc_prototype_scores(m.local.prototype,X);
        end
    end
    return
end
k = m.kernel;
Z = pacc_transform(k,X);
n = size(k.Z,1);
kn = min(n,32);
ridge = zeros(size(post));
local = ridge;
for start=1:256:size(X,1)
    rows = start:min(start+255,size(X,1));
    [G,S] = pacc_kernel(k,Z(rows,:),k.Z);
    if k.primal
        ridge(rows,:) = [Z(rows,:),ones(numel(rows),1)]*k.alpha;
    else
        ridge(rows,:) = G(:,k.centres)*k.alpha;
    end
    % Select neighbours without a Statistics Toolbox dependency.
    [val,idx] = sort(S,2,'descend');
    val = val(:,1:kn);
    idx = idx(:,1:kn);
    w = exp(12*(val-val(:,1)));
    w = w ./ sum(w,2);
    W = sparse(repmat((1:numel(rows))',kn,1),idx(:),w(:),numel(rows),n);
    local(rows,:) = full(W*k.Y);
end
channels{2} = min(1,max(0,ridge));
channels{3} = local;
end
