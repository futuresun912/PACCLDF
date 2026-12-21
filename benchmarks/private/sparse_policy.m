function opts = sparse_policy(name,folds)
% Reuse the reported percentages as conservative per-label caps. They
% were reported as averages, not as hard limits in the original paper.
switch name
    case 'emotions', cap = 0.273;
    case 'scene',    cap = 0.40;
    case 'medical',  cap = 0.104;
    otherwise,       cap = 0.20;
end
opts = struct('mode','sparse','maxFeatureFraction',cap,'largeScale',folds==3);
end
