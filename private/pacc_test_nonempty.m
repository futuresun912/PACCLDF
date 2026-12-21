function pacc_test_nonempty()
%PACC_TEST_NONEMPTY Compare constrained max-sum to exhaustive log scores.
% Test singletons, disconnected components, ties, colliders, a nonempty
% optimum with multiple positives, and log masses below exp underflow.
verify({[]},[-1e3; -1; 0; 1; 1e3],{[]});
verify({[],[],[]},[-1001 -1010 -1011; 0 0 0; -1 -1 -1; 3 -1 0],{[],[],[]});
% The best alternative can occur strictly below a fixed zero root.
verify({[],1},[-9 -1],{[],0});
[~,~,subtree] = pacc_infer({[],1},[-9 -1],{[],0});
assert(isequal(subtree,[0 1]));
verify({[],1},[-1 -3],{[],8});
[raw,~,alt] = pacc_infer({[],1},[-1 -3],{[],8});
assert(isequal(raw,[0 0]) && isequal(alt,[1 1]));
verify({[3 4 2],[],[],[],6,[],[]},zeros(1,7),{[5;-2;4],[],[],[],2,[],[]});
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(311,'twister');
for L = 2:8
    for rep = 1:10
        % Random vertex labels and edge directions on a forest.
        pa = cell(1,L);
        vertices = randperm(L);
        for k = 2:L
            if rand < 0.2, continue; end
            a = vertices(k);
            b = vertices(randi(k-1));
            if rand < 0.5
                pa{a}(end+1) = b;
            else
                pa{b}(end+1) = a;
            end
        end
        c = cell(1,L);
        for j = 1:L, c{j} = 2*randn(numel(pa{j}),1); end
        z = [randn(3,L)-4; randn(3,L); ones(1,L)*4; -1000-rand(1,L)];
        verify(pa,z,c);
    end
end
end

function verify(pa,z,c)
[n,L] = size(z);
states = mod(floor(bsxfun(@rdivide,(0:2^L-1)',2.^(0:L-1))),2);
scores = zeros(n,2^L);
for j = 1:L
    t = z(:,j);
    if ~isempty(pa{j}), t = t + (states(:,pa{j})*c{j}(:))'; end
    v = t.*(2*states(:,j)'-1);
    scores = scores + min(v,0)-log1p(exp(-abs(v)));
end
[raw,post] = pacc_infer(pa,z,c);
[y,p,alt] = pacc_infer(pa,z,c);
assert(isequal(y,raw) && isequal(p,post));
assert(all(any(alt,2)) && all(alt(:)==0 | alt(:)==1));
keep = any(raw,2);
assert(isequal(alt(keep,:),raw(keep,:)));
powers = (2.^(0:L-1))';
assert(max(abs(scores((1:n)' + n*(alt*powers))-max(scores(:,2:end),[],2))) < 1e-10);
assert(max(abs(scores((1:n)' + n*(raw*powers))-max(scores,[],2))) < 1e-10);
assert(max(max(abs(p-exp(scores)*states))) < 1e-10);
end
