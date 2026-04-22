dt = readtable('Raw0.csv');
dt = dt{:,:};
inp = dt(:,1);
out = dt(:,2);

mlm = islocalmin(out);
mlmx = islocalmax(out);

llm=find(mlm==1);
llmx=find(mlmx==1);

tp=llm(3); % normally 1
op=llmx(3); % normally 1

fq_inp = 1:op;
fq_out = out(fq_inp);
sq_inp = op+1:tp;
sq_out = out(sq_inp);

fq_out_n = (fq_out-min(fq_out));
fq_out_n = fq_out_n./max(fq_out_n);

sq_out_n = (sq_out-min(sq_out));
sq_out_n = sq_out_n./max(sq_out_n);

fq_ph = 2 * asin(sqrt(fq_out_n));
sq_ph = 2 * asin(sqrt(sq_out_n));
unwrp_ph = [fq_ph ;flip(sq_ph)+pi];
f=fit([1:tp]',unwrp_ph,'poly3');

x_fine = linspace(1,tp,1e6);
y_fine = f(x_fine);

y_select = ([0:255]/256)*2*pi;
k = y_fine-y_select;

[~,posExt] = min(abs(k),[],1);

x_select = round(x_fine(posExt));

lut = zeros(256,2);
lut(:,1) = uint8(y_select*256/2/pi);
lut(:,2) = uint8(x_select);


fileID = fopen('lutGlobal101121.txt','w');
for i=1:256
    i
    x
    y
    x = lut(i,1);
    y = lut(i,2);
    fprintf(fileID,'%u %u\n',x,y);
end
fclose(fileID);