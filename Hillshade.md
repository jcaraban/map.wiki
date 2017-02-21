# Hillshade

The following Python script computes the hillshade of a digital elevation model (DEM) following Horn’s formulation [1]. This algorithms draws a self-shadowing effect on top of the DEM according to some specific azimuth and altitude angles of the sun. Hillshade creates a sense of topographic relief, as if the DEM was three-dimensional model affected by the sun's rays.

A straightforward and illustrative implementation of hillshade is shown below:

```{.py}
	from map import * ## Parallel Map Algebra		# This is it, a Python import. Now the python script
	PI = 3.141593									# will execute the Map Algebra operations in parallel

	def hori(dem, dist):							# Functions are just fine, the will be 'inlined' so that
		h = [ [1, 0, -1],							# they don't get in the way of the auto-parallelization
			  [2, 0, -2],
			  [1, 0, -1] ]							# Parallel convolutions (Focal Op) are easily applied to
		return convolve(dem,h) / 8 / dist			# the raster using a filter of NxM weights and 'convolve'

	def vert(dem, dist):							# Raster copies like in 'd = dem' are optimized away
		d = dem
		v = 1*d(-1,-1) +2*d(0,-1) +1*d(1,-1)		# An alternative way of applying Focal Ops is through the
		   +0*d(-1,0)  +0*d(0,0)  +0*d(1,0)			# __call__ operator and the relative neighbor coordinates
		   -1*d(-1,1)  -2*d(0,1)  -1*d(1,1)			# This code is virtually similar to the convolution above,
		return v / 8 / dist 						# but it uses different weights (i.e. vertical derivative)

	def slope(dem, dist=1):							
		x = hori(dem,dist)							# Since functions are 'inlined', the framework can apply
		y = vert(dem,dist)							# interprocedural optimizations between 'hori' and 'vert'
		z = atan(sqrt(x*x + y*y))
		return z									# 'returns' are also optimized; there is no copy of data

	def aspect(dem, dist=1):						# We use Global Value Numbering (Click 95) and therefore
		x = hori(dem,dist)							# interprocedural optimizations also happen in nested scopes
		y = vert(dem,dist)							# e.g. when both 'slope' and 'aspect' call 'hori' and 'vert'
		z1 = (x!=0) * atan2(y,-x)
		z1 = z1 + (z1<0) * (PI*2)					# Currently we employ a pure data flow model with no
		z0 = (x==0) * ((y>0)*(PI/2)					# control flow graph, thus 'branching' is not possible.
		   + (y<0)*(PI*2-PI/2))						# The alternative is to use the con(bool,if,else) function
		return z1 + z0								# or the boolean technique employed in the code to the left

	def hillshade(dem, zenith, azimuth):			# The framework applies ordinary compilers techniques:
		zr = (90 - float(zenith)) / 180*PI			# arithmetic simplification, constant folding/ propagation,
		ar = 360 - float(azimuth) + 90				# copy propagation, common subexpression elimination and
		ar = ar - 360 if (ar > 360) else ar			# dead code elimination. e.g. all this constants are folded.
		ar = ar / 180 * PI 							
		hs = cos(zr) * cos(slope(dem)) +			# Note how simply is the code, yet it generates parallel
			 sin(zr) * sin(slope(dem)) *			# OpenCL code that executes in powerful GPU devices.
			 cos(ar - aspect(dem))
		return hs									# Oh, and memory is not a limitation, rasters larger than
													# GPU memory can be processed seamlessly. For example,
	dem = read('in_file_path')						# read(...) can open 1 TB nation-wide rasters w/o problem
	out = hillshade(dem,45,315)
	write(out,'out_file_path')						# And finally we write the output results, the hillshade!
```
The actual source file for the hillshade script can be found [here].(https://github.com/jcaraban/map/blob/master/python/hill.py)

## Graph of Dependencies

When the Python script is executed the raster operations are not carried out immediately, but are used to extract a dependency graph. The graph is analyized and the operations are fuse according to their Map Algebra classes (Local,Focal,Zonal,Global). Hillshade presents of 2 Focal operations (the convolutions for the derivatives), while the rest are all Local operations. The Local pattern always fuses seamlessly and as a result the Hillshade nodes can be merged into a single group. This implies that all operations can be executed within one OpenCl kernel, which saves memory movements from/ to global memory. The graph is presented below:

![](https://raw.githubusercontent.com/wiki/jcaraban/map/hill-nodes.png)

### OpenCL Kernel Code

* Implementing the above equation in VisionCpp:
```cpp
    // code...
```
The image below shows the original DEM, the intermediate Aspect and Slope, the final Hillshade and elevation colormap tinted by the hillshade. The rasters were visualized with ArcMap, since this proyect does not implement visualization routines.

![](https://raw.githubusercontent.com/wiki/jcaraban/map/hill-image.png)

### References

[1] Horn BKP (1981) Hill shading and the reflectance map. Proc IEEE 69:14–47. doi: 10.1109/PROC.1981.11918
