function prepare_synthetic(folder,seeds)
%PREPARE_SYNTHETIC Rebuild and audit independent synthetic benchmarks.
%   prepare_synthetic('synthetic',[1009 2027])
% Existing files must agree with the reconstruction. No files are replaced.
if nargin<1, folder = 'synthetic'; end
if nargin<2, seeds = [1009 2027]; end
validateattributes(seeds,{'numeric'},{'real','nonempty','vector','integer','>=',1,'<',2147483647});
names = {'data40-10','data80-10','data120-20','data160-20','data400-60','data800-60'};
for seed = reshape(seeds,1,[])
    dest = fullfile(folder,num2str(seed));
    if ~isfolder(dest), mkdir(dest); end
    for i = 1:numel(names)
        name = names{i};
        state = rng;
        [data,Y,meta] = paccldf_synthetic(name,seed);
        assert(isequal(state,rng),'The generator changed the global RNG.');
        [n,d] = size(data);
        assert(isequal(sort([meta.relevant meta.irrelevant meta.redundant]),1:d));
        assert(numel(meta.relevant)==d/2 && numel(meta.irrelevant)==d/4);
        assert(isequal(data(:,meta.redundant),data(:,meta.redundantSource)));
        assert(all(abs(data(:))<=1));
        clean = xor(Y,meta.noiseMask);
        signal = data(:,meta.relevant);
        for j = 1:size(Y,2)
            inside = max(abs(signal-meta.center(j,:)),[],2)<=meta.halfEdge(j);
            assert(isequal(clean(:,j),inside),'Inconsistent label geometry.');
        end
        assert(all(clean(sub2ind(size(clean),(1:n)',meta.owner))));
        target = Y.';
        path = fullfile(dest,[name '.mat']);
        if exist(path,'file')==2
            old = load(path,'data','target','meta');
            assert(isequal(data,old.data) && isequal(target,old.target) && ...
                old.meta.seed==seed && old.meta.reconstructed && ...
                isequal(meta.noiseMask,old.meta.noiseMask) && ...
                isequal(meta.relevant,old.meta.relevant) && ...
                isequal(meta.irrelevant,old.meta.irrelevant) && ...
                isequal(meta.redundant,old.meta.redundant) && ...
                isequal(meta.redundantSource,old.meta.redundantSource), ...
                'Existing file differs. Choose a new destination.');
        else
            save(path,'data','target','meta','-v7');
        end
        fprintf('%s | cardinality %.4f | distinct sets %d | flip rate %.5f\n', ...
            path,nnz(Y)/n,size(unique(Y,'rows'),1),meta.noiseRate);
    end
end
end
