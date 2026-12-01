function mpc = case2_tube
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
 1 3 100 0 0 0 1 1 0 100 1 1.2 0.8;
 2 2 100 0 0 0 1 1 0 100 1 1.2 0.8;
];
mpc.gen = [
 1 100 0 300 -300 1 100 1 300 0;
 2 100 0 50 1 1 100 1 300 0;
];
mpc.branch = [
 1 2 0 1 0 200 200 200 0 0 1 -80 80;
];
mpc.gencost = [
 2 0 0 3 .01 1 0;
 2 0 0 3 .01 1 0;
];
