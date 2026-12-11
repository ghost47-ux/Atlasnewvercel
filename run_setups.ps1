$days=@("2026-11-16","2026-11-17","2026-11-18","2026-11-19","2026-11-20")
foreach($d in $days){
  $f="probe_out/setups3_"+($d -replace "-","")+".json"
  & "C:\Users\Monarch Group\AppData\Local\Programs\Python\Python313\python.exe" probe_setups.py --days $d --step 1 --out $f
}