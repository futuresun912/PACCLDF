function [pred,scores,reference,nonempty] = PACCLDF_predict(model,X)
%PACCLDF_PREDICT Return decisions, ranking scores and the fitted node model's MAP.
% Output four is the separate best nonempty label set under the polytree.
% With auxiliaries the score is a mixture, before any set correction.
% MAP-only prediction returns the fitted polytree marginals. Thresholding
% either output at 0.5 need not recover the final binary decisions.
validateattributes(X,{'numeric','logical'},{'2d','nonempty','real','finite','ncols',model.dimension});
if nargout>3
    [reference,channels,nonempty] = pacc_channels(model,full(double(X)));
else
    [reference,channels] = pacc_channels(model,full(double(X)));
end
if numel(channels)==1
    pred = reference;
    scores = channels{1};
else
    [pred,scores] = pacc_decode(channels,model.calibration,model);
end
end
