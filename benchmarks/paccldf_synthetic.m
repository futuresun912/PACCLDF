function [X,Y,meta] = paccldf_synthetic(name,seed)
%PACCLDF_SYNTHETIC Reconstruct one synthetic task from Table 3.
% [X,Y,meta] = paccldf_synthetic('data40-10',1009)
% X and Y have one row per instance. Ground truth in meta is for auditing
% only. Never pass it to training, model selection or prediction.
%
% Geometry and sampling follow Tomas et al. (2014), sections 3.2 and 3.3,
% DOI 10.1016/j.entcs.2014.01.025. The PACC-LDF article specifies the
% dimensions, feature proportions and bit flip probability but does not
% give the exact geometry, half-edges, random seeds or original folds.
% These are independent reconstructions using the cited generator defaults.
if nargin < 2, seed = 1009; end
validateattributes(seed,{'numeric'},{'scalar','integer','real','>=',1,'<',2147483647});
names = {'data40-10','data80-10','data120-20','data160-20','data400-60','data800-60'};
dims = [500 40 10; 500 80 10; 1000 120 20; 1000 160 20; 2000 400 60; 2000 800 60];
i = find(strcmpi(name,names));
assert(isscalar(i),'Unknown synthetic benchmark name.');
n = dims(i,1);
m = dims(i,2);
q = dims(i,3);
d = m/2;

% Local uniform stream preserves the caller's RNG state in MATLAB and
% Octave. The dataset index differentiates streams sharing a user seed.
start = 1+mod(double(seed)-1+104729*(i-1),2147483646);
u = uniform_stream(start, q + q*d + n*d + n*m/4 + d + n*q + m + n);
pos = 0;
minEdge = (q/10+1)/q;
maxEdge = 0.8;
edge = minEdge+(maxEdge-minEdge)*draw(q,1);
center = (2*draw(q,d)-1).*(1-edge);

% Largest remainders avoid losing or adding cases by independent rounding.
quota = n*edge/sum(edge);
count = floor(quota);
[~,priority] = sort(quota-count,'descend');
remaining = n-sum(count);
count(priority(1:remaining)) = count(priority(1:remaining))+1;
owner = repelem((1:q)',count);
signal = center(owner,:) + (2*draw(n,d)-1).*edge(owner);
nuisance = 2*draw(n,m/4)-1;
[~,cols] = sort(draw(1,d));
source = cols(1:m/4);
X = [signal nuisance signal(:,source)];
clean = false(n,q);
for j = 1:q
    clean(:,j) = all(abs(signal-center(j,:))<=edge(j),2);
end
assert(all(any(clean,2)),'Generated point outside its defining cube.');
flips = draw(n,q)<0.02;
Y = double(xor(clean,flips));

% Hide feature roles and cube order from downstream estimators.
[~,perm] = sort(draw(1,m));
[~,rows] = sort(draw(n,1));
X = X(rows,perm);
Y = Y(rows,:);
inverse = zeros(1,m);
inverse(perm) = 1:m;
meta.name = names{i};
meta.seed = double(seed);
meta.streamSeed = start;
meta.reconstructed = true;
meta.relevant = inverse(1:d);
meta.irrelevant = inverse(d+1:d+m/4);
meta.redundant = inverse(d+m/4+1:m);
meta.redundantSource = inverse(source);
meta.halfEdge = edge;
meta.center = center;
meta.count = count;
meta.owner = owner(rows);
meta.noise = 0.02;
meta.noiseMask = flips(rows,:);
meta.noiseRate = nnz(flips)/numel(flips);
meta.largeScale = i>4;
if meta.largeScale, meta.featureFraction = 0.05; else, meta.featureFraction = 0.15; end
meta.folds = 5-2*double(meta.largeScale);

    function v = draw(a,b)
        v = reshape(u(pos+(1:a*b)),a,b);
        pos = pos+a*b;
    end
end

function u = uniform_stream(seed,n)
% Park-Miller (48271). Generate consecutive blocks using powers of the
% multiplier. Split each block product to keep integer arithmetic exact
% in binary64, since a product of two independent 31-bit values may round.
p = 2147483647;
a = 48271;
block = 1024;
power = zeros(block,1);
power(1) = a;
for k = 2:block
    power(k) = mod(a*power(k-1),p);
end
states = zeros(1,ceil(n/block));
states(1) = seed;
step = power(end);
for k = 2:numel(states)
    s = states(k-1);
    states(k) = mod(mod(floor(s/65536)*step,p)*65536 + mod(s,65536)*step,p);
end
hi = floor(states/65536);
lo = mod(states,65536);
values = mod(mod(power*hi,p)*65536 + power*lo,p);
u = reshape(values(1:n),[],1)/p;
end
