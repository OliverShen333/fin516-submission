# Slurm templates

Templates preserve CPU, memory, time, partition and QOS requests from the source scripts named in resources.json. They accept a copied script name followed by its original arguments. Export the configuration before sbatch; submit each dependent layer after its inputs complete. Choose array concurrency using live cluster limits. Job limits are allocation ceilings. Full-stage elapsed times have not been measured in this package.
