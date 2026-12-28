# prints how many whole GB a further job may take: the smaller one of the free RAM and the free committed memory. If Windows manages the page file it grows on demand (pagegrow.py: from 52 to 88 GB without a refused request), so the budget is 76 GB of committed memory instead of the current limit.
$o=Get-CimInstance Win32_OperatingSystem;$f=$o.FreeVirtualMemory/1MB
if((Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile){$f=76-($o.TotalVirtualMemorySize/1MB-$f)}
[math]::Floor([math]::Max(0,[math]::Min($o.FreePhysicalMemory/1MB,$f)))
