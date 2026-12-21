function pacc_test_lift()
% A repeated pair can outweigh weak contrary evidence, but the decoder
% must still allow a high-confidence set missing from the training support.
m.prior = [.5 .5];
m.support = log([2 2]);
m.sets = sparse([1 1;0 0]);
m.lift = log([2 2]);
m.nonempty = false;
cal = struct('weights',[1 0 0],'threshold',.5,'exponent',0,'setBonus',.06);
s = [.9 .45;.9 .1];
channels = {s s s};
p = pacc_decode(channels,cal,m);
assert(isequal(p,logical([1 0;1 0])));
cal.setLift = true;
[q,score] = pacc_decode(channels,cal,m);
assert(isequal(q,logical([1 1;1 0])) && isequal(score,s));
% Raising the cost of changing the rare label can reverse the correction.
m.prior = [.9 .1];
r = pacc_decode(channels,cal,m);
assert(isequal(r,p));
end
