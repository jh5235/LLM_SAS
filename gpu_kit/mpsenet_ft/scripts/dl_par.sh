cd "$1"
get(){ curl -sL --retry 5 --retry-delay 5 -C - -o "$1" "$2"; echo "$1 rc=$?" >> dl.log; }
get esc50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip &
get vs16k.zip "https://www.dropbox.com/s/c5ace70qh1vbyzb/vs_release_16k.zip?dl=1" &
get musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz &
for k in PRESTO PCAFETER OMEETING; do get ${k}_16k.zip https://zenodo.org/api/records/1227121/files/${k}_16k.zip/content & done
wait; echo ALLDONE >> dl.log
