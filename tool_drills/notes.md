# How to Reason with NCU

Here is a speed of light table from bugs02 of `tools_drills`:
```
      ----------------------- ----------- ------------                        
      Metric Name             Metric Unit Metric Value                        
      ----------------------- ----------- ------------                        
      DRAM Frequency                  Ghz         4.73                        
      SM Frequency                    Mhz       584.13                        
      Elapsed Cycles                cycle       23,293                        
      Memory Throughput                 %        69.84                        
      DRAM Throughput                   %        69.84                        
      Duration                         us        39.87                        
      L1/TEX Cache Throughput           %        44.72                        
      L2 Cache Throughput               %        24.23                        
      SM Active Cycles              cycle    20,445.33                        
      Compute (SM) Throughput           %        37.18                        
      ----------------------- ----------- ------------                        
```
1. `Duration 39.87us` so kernel took roughly 40us.
2. `Memory Throughput 69.84% ` vs `Compute Throughput 37.18%` so Memory >
Compute, the kernel is memory bound

There are 4 options here:
- memory > compute: memory bound: coalesced access fusion, vector loads,
  better reuse.
- compute > memory: compute bound: pipe utilisation, tensor cores.
- compute == memory or both high like > 60-70%: near the roof, nothing left
- compute == memory or both low like < 30%: latency bound: check waves and
  occupancy. below 1 wave means too little work for gpu.

Here is launch and occupancy sections from ncu:
```
      Section: Launch Statistics                                              
      -------------------------------- --------------- ---------------        
      Metric Name                          Metric Unit    Metric Value        
      -------------------------------- --------------- ---------------        
      Block Size                                                   128        
      Function Cache Configuration                     CachePreferNone        
      Grid Size                                                  8,192        
      Registers Per Thread             register/thread              16        
      Shared Memory Configuration Size           Kbyte           32.77        
      Driver Shared Memory Per Block        byte/block               0        
      Dynamic Shared Memory Per Block       byte/block               0        
      Static Shared Memory Per Block        byte/block             512        
      # SMs                                         SM              40        
      Stack Size                                                 1,024        
      Threads                                   thread       1,048,576        
      # TPCs                                                        20        
      Enabled TPC IDs                                              all        
      Uses Green Context                                             0        
      Waves Per SM                                               25.60        
      -------------------------------- --------------- ---------------        
                                                                              
      Section: Occupancy                                                      
      ------------------------------- ----------- ------------                
      Metric Name                     Metric Unit Metric Value                
      ------------------------------- ----------- ------------                
      Block Limit SM                        block           16                
      Block Limit Registers                 block           32                
      Block Limit Shared Mem                block           64                
      Block Limit Warps                     block            8                
      Theoretical Active Warps per SM        warp           32                
      Theoretical Occupancy                     %          100                
      Achieved Occupancy                        %        83.37                
      Achieved Active Warps Per SM           warp        26.68                
      ------------------------------- ----------- ------------                
```
1. Waves Per SM 25.60: above 1, so that means gpu is saturated.
2. occupancy: measures how many warps an SM can hold at once. Closer the
Achieved Active Warps Per SM is to Theoretical Theoretical Active Warps Per
SM, the more warps are available for switching while waiting memory
