SetFactory("OpenCASCADE");

// lc = 1.0;
lc = 0.7;

// Point(1) = {-1.0, -1.0, 0, lc};
// Point(2) = {1.0, -1.0, 0, lc};
// Point(3) = {1.0, 1.0, 0, lc};
// Point(4) = {-1.0, 1.0, 0, lc};
// Point(5) = {1.0, 0.0, 0, lc/4};
// Point(6) = {0.0, 0.0, 0, lc/4};

Point(1) = {-1.0, -1.0, 0, lc};
Point(2) = {1.0, -1.0, 0, lc};
Point(3) = {1.0, 1.0, 0, lc};
Point(4) = {-1.0, 1.0, 0, lc};
Point(5) = {1.0, 0.0, 0, lc};
Point(6) = {0.0, 0.0, 0, lc};

Line(1) = {1,2};
Line(2) = {2,5};
Line(3) = {5,6};
Line(4) = {5,3};
Line(5) = {3,4};
Line(6) = {4,1};

Line Loop(1) = {1,2,4,5,6};

Plane Surface(1) = {1};

Line{3} In Surface{1}; 
// https://gmsh.geuz.narkive.com/dSlCzYCw/internal-boundaries-in
// https://stackoverflow.com/questions/59920312/add-internal-boundary-or-crack-in-pygmsh-gmsh

Physical Point("dirichlet_points", 5) = {1,2,3,4,5,6};

Physical Curve("dirichlet_surfaces", 6) = {1,2,3,4,5,6};
