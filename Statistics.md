## Graph of Dependencies

<img src="https://raw.githubusercontent.com/wiki/jcaraban/map/stats-nodes.png" width="512">

## OpenCL Kernel Code

```cpp
kernel void krn2477221412142453674
(
	global float *IN_34, float IN_34v, uchar IN_34f,
	float IN_44v,
	int IN_48v,
	int IN_53v,
	global float *OUT_35, int idx_35,
	global float *OUT_36, int idx_36,
	global float *OUT_38, int idx_38,
	global float *OUT_41, int idx_41,
	global float *OUT_46, int idx_46,
	global float *OUT_50, int idx_50,
	global float *OUT_55, int idx_55,
	const int BS0,
	const int BS1,
	const int BC0,
	const int BC1,
	const int GS0,
	const int GS1,
	const int GN0,
	const int GN1
)
{
	float F32_34, F32_44, F32_35, F32_36, F32_38, F32_41, F32_45, F32_46, F32_49, F32_50, F32_54, F32_55;
	int S32_48, S32_53;
	local float F32S_35[256];
	local float F32S_36[256];
	local float F32S_38[256];
	local float F32S_41[256];
	local float F32S_46[256];
	local float F32S_50[256];
	local float F32S_55[256];
	
	int gc0 = get_local_id(0);
	int gc1 = get_local_id(1);
	int GC0 = get_group_id(0);
	int GC1 = get_group_id(1);
	int bc0 = get_global_id(0);
	int bc1 = get_global_id(1);
	
	// Previous to ZONAL core

	if (bc0 < BS0 && bc1 < BS1)
	{
		F32_34 = LOAD_L_F32(IN_34);
		F32_44 = IN_44v;
		S32_48 = IN_48v;
		S32_53 = IN_53v;
		F32_45 = F32_44 / F32_34;
		F32_49 = pow(F32_34,S32_48);
		F32_54 = pow(F32_34,S32_53);
		F32S_35[(gc1)*GS0+gc0] = F32_34;
		F32S_36[(gc1)*GS0+gc0] = F32_34;
		F32S_38[(gc1)*GS0+gc0] = F32_34;
		F32S_41[(gc1)*GS0+gc0] = F32_34;
		F32S_46[(gc1)*GS0+gc0] = F32_45;
		F32S_50[(gc1)*GS0+gc0] = F32_49;
		F32S_55[(gc1)*GS0+gc0] = F32_54;
	}
	else
	{
		F32S_35[(gc1)*GS0+gc0] = -INFINITY;
		F32S_36[(gc1)*GS0+gc0] = INFINITY;
		F32S_38[(gc1)*GS0+gc0] = 0;
		F32S_41[(gc1)*GS0+gc0] = 1;
		F32S_46[(gc1)*GS0+gc0] = 0;
		F32S_50[(gc1)*GS0+gc0] = 0;
		F32S_55[(gc1)*GS0+gc0] = 0;
	}
	
	// Zonal core

	for (int i=GS0*GS1/2; i>0; i/=2) {
		barrier(CLK_LOCAL_MEM_FENCE);
		if ((gc1)*GS0+gc0 < i)
		{
			F32S_35[(gc1)*GS0+gc0] = max(F32S_35[(gc1)*GS0+gc0], F32S_35[(gc1)*GS0+gc0 + i]);
			F32S_36[(gc1)*GS0+gc0] = min(F32S_36[(gc1)*GS0+gc0], F32S_36[(gc1)*GS0+gc0 + i]);
			F32S_38[(gc1)*GS0+gc0] = F32S_38[(gc1)*GS0+gc0] + F32S_38[(gc1)*GS0+gc0 + i];
			F32S_41[(gc1)*GS0+gc0] = F32S_41[(gc1)*GS0+gc0] * F32S_41[(gc1)*GS0+gc0 + i];
			F32S_46[(gc1)*GS0+gc0] = F32S_46[(gc1)*GS0+gc0] + F32S_46[(gc1)*GS0+gc0 + i];
			F32S_50[(gc1)*GS0+gc0] = F32S_50[(gc1)*GS0+gc0] + F32S_50[(gc1)*GS0+gc0 + i];
			F32S_55[(gc1)*GS0+gc0] = F32S_55[(gc1)*GS0+gc0] + F32S_55[(gc1)*GS0+gc0 + i];
		}
	}
	
	if (gc0 == 0 && gc1 == 0)
	{
		atomicMAX( (global char*)OUT_35+idx_35 , F32S_35[(gc1)*GS0+gc0]);
		atomicMIN( (global char*)OUT_36+idx_36 , F32S_36[(gc1)*GS0+gc0]);
		atomicSUM( (global char*)OUT_38+idx_38 , F32S_38[(gc1)*GS0+gc0]);
		atomicPROD( (global char*)OUT_41+idx_41 , F32S_41[(gc1)*GS0+gc0]);
		atomicSUM( (global char*)OUT_46+idx_46 , F32S_46[(gc1)*GS0+gc0]);
		atomicSUM( (global char*)OUT_50+idx_50 , F32S_50[(gc1)*GS0+gc0]);
		atomicSUM( (global char*)OUT_55+idx_55 , F32S_55[(gc1)*GS0+gc0]);
	}
	
	// Posterior to ZONAL core

	if (bc0 < BS0 && bc1 < BS1)
	{
	}
}
```
```cpp
kernel void krn13321570749644220509
(
	global float *IN_34, float IN_34v, uchar IN_34f,
	float IN_36v,
	float IN_37v,
	float IN_40v,
	int IN_48v,
	global float *OUT_60, int idx_60,
	global float *OUT_65, int idx_65,
	const int BS0,
	const int BS1,
	const int BC0,
	const int BC1,
	const int GS0,
	const int GS1,
	const int GN0,
	const int GN1
)
{
	float F32_34, F32_36, F32_37, F32_40, F32_58, F32_59, F32_60, F32_63, F32_64, F32_65;
	int S32_48;
	local float F32S_60[256];
	local float F32S_65[256];
	
	int gc0 = get_local_id(0);
	int gc1 = get_local_id(1);
	int GC0 = get_group_id(0);
	int GC1 = get_group_id(1);
	int bc0 = get_global_id(0);
	int bc1 = get_global_id(1);
	
	// Previous to ZONAL core

	if (bc0 < BS0 && bc1 < BS1)
	{
		F32_34 = LOAD_L_F32(IN_34);
		F32_36 = IN_36v;
		F32_37 = IN_37v;
		F32_40 = IN_40v;
		S32_48 = IN_48v;
		F32_58 = F32_34 - F32_40;
		F32_59 = pow(F32_58,S32_48);
		F32_63 = F32_59 - F32_36;
		F32_64 = F32_63 / F32_37;
		F32S_60[(gc1)*GS0+gc0] = F32_59;
		F32S_65[(gc1)*GS0+gc0] = F32_64;
	}
	else
	{
		F32S_60[(gc1)*GS0+gc0] = 0;
		F32S_65[(gc1)*GS0+gc0] = 0;
	}
	
	// Zonal core

	for (int i=GS0*GS1/2; i>0; i/=2) {
		barrier(CLK_LOCAL_MEM_FENCE);
		if ((gc1)*GS0+gc0 < i)
		{
			F32S_60[(gc1)*GS0+gc0] = F32S_60[(gc1)*GS0+gc0] + F32S_60[(gc1)*GS0+gc0 + i];
			F32S_65[(gc1)*GS0+gc0] = F32S_65[(gc1)*GS0+gc0] + F32S_65[(gc1)*GS0+gc0 + i];
		}
	}
	
	if (gc0 == 0 && gc1 == 0)
	{
		atomicSUM( (global char*)OUT_60+idx_60 , F32S_60[(gc1)*GS0+gc0]);
		atomicSUM( (global char*)OUT_65+idx_65 , F32S_65[(gc1)*GS0+gc0]);
	}
	
	// Posterior to ZONAL core

	if (bc0 < BS0 && bc1 < BS1)
	{
	}
}
```