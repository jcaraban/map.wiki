# Hillshade

The following Python script computes the hillshade of a digital elevation model (DEM) following Horn’s formulation [1]. This algorithms draws a self-shadowing effect on top of the DEM according to some specific azimuth and altitude angles of the sun. Hillshade creates a sense of topographic relief, as if the DEM was three-dimensional model affected by the sun's rays.

A straightforward and illustrative implementation of hillshade is shown below:

```{.py}
from map import * ## Parallel Map Algebra	# This is it, a Python import. Now the python script
PI = 3.141593								# will execute the Map Algebra operations in parallel

def hori(dem, dist):						# Functions are just fine, the will be 'inlined' so that
	h = [ [1, 0, -1],						# they don't get in the way of the auto-parallelization
		  [2, 0, -2],
		  [1, 0, -1] ]						# Parallel convolutions (Focal Op) are easily applied to
	return convolve(dem,h) / 8 / dist		# the raster using a filter of NxM weights and 'convolve'

def vert(dem, dist):						# Raster copies like in 'd = dem' are optimized away
	d = dem
	v = 1*d(-1,-1) +2*d(0,-1) +1*d(1,-1)	# An alternative way of applying Focal Ops is through the
	   +0*d(-1,0)  +0*d(0,0)  +0*d(1,0)		# __call__ operator and the relative neighbor coordinates
	   -1*d(-1,1)  -2*d(0,1)  -1*d(1,1)		# This code is virtually similar to the convolution above,
	return v / 8 / dist 					# but it uses different weights (i.e. vertical derivative)

def slope(dem, dist=1):						
	x = hori(dem,dist)						# Since functions are 'inlined', the framework can apply
	y = vert(dem,dist)						# interprocedural optimizations between 'hori' and 'vert'
	z = atan(sqrt(x*x + y*y))
	return z								# 'returns' are also optimized; there is no copy of data

def aspect(dem, dist=1):					# We use Global Value Numbering (Click 95) and therefore
	x = hori(dem,dist)						# interprocedural optimizations also happen in nested scopes
	y = vert(dem,dist)						# e.g. when both 'slope' and 'aspect' call 'hori' and 'vert'
	z1 = (x!=0) * atan2(y,-x)
	z1 = z1 + (z1<0) * (PI*2)				# Currently we employ a pure data flow model with no
	z0 = (x==0) * ((y>0)*(PI/2)				# control flow graph, thus 'branching' is not possible.
	   + (y<0)*(PI*2-PI/2))					# The alternative is to use the con(bool,if,else) function
	return z1 + z0							# or the boolean technique employed in the code to the left

def hillshade(dem, zenith, azimuth):		# The framework applies ordinary compilers techniques:
	zr = (90 - float(zenith)) / 180*PI		# arithmetic simplification, constant folding/ propagation,
	ar = 360 - float(azimuth) + 90			# copy propagation, common subexpression elimination and
	ar = ar - 360 if (ar > 360) else ar		# dead code elimination. e.g. all this constants are folded.
	ar = ar / 180 * PI 							
	hs = cos(zr) * cos(slope(dem)) +		# Note how simply is the script, yet it generates parallel
		 sin(zr) * sin(slope(dem)) *		# OpenCL kernel code that executes in powerful GPU devices.
		 cos(ar - aspect(dem))
	return hs								# Oh, and memory is not a limitation, rasters larger than
											# GPU memory can be processed seamlessly. For example,
dem = read('in_file_path')					# read(...) can open 1 TB nation-wide rasters w/o problem
out = hillshade(dem,45,315)
write(out,'out_file_path')					# And finally we write the output results, the hillshade!
```
The actual source file for the hillshade script can be found [here](https://github.com/jcaraban/map/blob/master/python/hill.py).

## Graph of Dependencies

When the Python script is executed the raster operations are not carried out immediately, but are used to extract a dependency graph. The graph is analyized and the operations are fuse according to their Map Algebra classes (Local,Focal,Zonal,Global). Hillshade presents of 2 Focal operations (the convolutions for the derivatives), while the rest are all Local operations. The Local pattern always fuses seamlessly and as a result the Hillshade nodes can be merged into a single group. This implies that all operations can be executed within one OpenCl kernel, which saves memory movements from/ to global memory. The graph is presented below:

![](https://raw.githubusercontent.com/wiki/jcaraban/map/hill-nodes.png)

### OpenCL Kernel Code

* The generated OpenCL kernel code looks like:
```cpp
kernel void krn7515591183092765465
(
	TYPE_VAR_LIST(float,IN_43),
	int IN_45v,
	int IN_53v,
	float IN_57v,
	float IN_60v,
	int IN_62v,
	float IN_68v,
	float IN_73v,
	float IN_76v,
	float IN_81v,
	global float *OUT_85,
	const int BS0,
	const int BS1,
	const int BC0,
	const int BC1,
	const int GS0,
	const int GS1
)
{
	float F32_43, F32_57, F32_60, F32_68, F32_73, F32_76, F32_81, F32_44, F32_46,
		  F32_47, F32_48, F32_49, F32_50, F32_51, F32_52, F32_54, F32_55, F32_56,
		  F32_58, F32_59, F32_61, F32_64, F32_65, F32_66, F32_69, F32_70, F32_74,
		  F32_77, F32_78, F32_79, F32_80, F32_82, F32_83, F32_84, F32_85;
	uchar U8_63, U8_67, U8_71, U8_72, U8_75;
	int S32_45, S32_53, S32_62;
	local float F32S_43[324];
	
	int gc0 = get_local_id(0);
	int gc1 = get_local_id(1);
	int bc0 = get_global_id(0);
	int bc1 = get_global_id(1);
	int H0 = 1;
	int H1 = 1;
	
	int S32L_44[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
	int S32L_47[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};
	
	// Previous to FOCAL core

	if (bc0 < BS0 && bc1 < BS1) {
		for (int i=0; i<((GS1+2*H1)*(GS0+2*H0)-1)/(GS0*GS1)+1; i++)
		{
			int proj = (gc1)*GS0+gc0 + i*(GS0*GS1);
			if (proj >= (GS1+2*H1)*(GS0+2*H0)) continue;
			int gc0 = proj % ((GS0+2*H0)) / 1;
			int gc1 = proj % ((GS1+2*H1)*(GS0+2*H0)) / (GS0+2*H0);
			int bc0 = get_group_id(0)*GS0 + gc0 - H0;
			int bc1 = get_group_id(1)*GS1 + gc1 - H1;
			
			F32_43 = LOAD_F_F32(IN_43);
			F32S_43[(gc1)*(GS0+H0*2)+gc0] = F32_43;
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	
	// FOCAL core

	if (bc0 < BS0 && bc1 < BS1)
	{
		F32_44 = 0;
		for (int i1=-1; i1<=1; i1++) {
			for (int i0=-1; i0<=1; i0++) {
				F32_44 += LOAD_X_F32S(F32S_43) * LOAD_X_S32L(S32L_44);
			}
		}
		F32_47 = 0;
		for (int i1=-1; i1<=1; i1++) {
			for (int i0=-1; i0<=1; i0++) {
				F32_47 += LOAD_X_F32S(F32S_43) * LOAD_X_S32L(S32L_47);
			}
		}
	}
	
	// Posterior to FOCAL core

	if (bc0 < BS0 && bc1 < BS1) {
		F32_43 = LOAD_L_F32(IN_43);
		S32_45 = IN_45v;
		S32_53 = IN_53v;
		F32_57 = IN_57v;
		F32_60 = IN_60v;
		S32_62 = IN_62v;
		F32_68 = IN_68v;
		F32_73 = IN_73v;
		F32_76 = IN_76v;
		F32_81 = IN_81v;
		F32_46 = F32_44 / S32_45;
		F32_48 = F32_47 / S32_45;
		F32_49 = F32_46 * F32_46;
		F32_50 = F32_48 * F32_48;
		F32_51 = F32_49 + F32_50;
		F32_52 = sqrt(F32_51);
		F32_54 = S32_53 * F32_52;
		F32_55 = atan(F32_54);
		F32_56 = cos(F32_55);
		F32_58 = F32_57 * F32_56;
		F32_59 = sin(F32_55);
		F32_61 = F32_60 * F32_59;
		U8_63 = F32_46 != S32_62;
		F32_64 = -F32_46;
		F32_65 = atan2(F32_48,F32_64);
		F32_66 = U8_63 * F32_65;
		U8_67 = F32_66 < S32_62;
		F32_69 = U8_67 * F32_68;
		F32_70 = F32_66 + F32_69;
		U8_71 = F32_46 == S32_62;
		U8_72 = F32_48 > S32_62;
		F32_74 = U8_72 * F32_73;
		U8_75 = F32_48 < S32_62;
		F32_77 = U8_75 * F32_76;
		F32_78 = F32_74 + F32_77;
		F32_79 = U8_71 * F32_78;
		F32_80 = F32_70 + F32_79;
		F32_82 = F32_81 - F32_80;
		F32_83 = cos(F32_82);
		F32_84 = F32_61 * F32_83;
		F32_85 = F32_58 + F32_84;
		OUT_85[(bc1)*BS0+bc0] = F32_85;
	}
}
```
The image below shows the original DEM, the intermediate Aspect and Slope, the final Hillshade and elevation colormap tinted by the hillshade. The rasters were visualized with ArcMap, since this proyect does not implement visualization routines.

![](https://raw.githubusercontent.com/wiki/jcaraban/map/hill-image.png)

### References

[1] [Horn BKP (1981) Hill shading and the reflectance map. Proc IEEE 69:14–47](http://ieeexplore.ieee.org/abstract/document/1456186/)
