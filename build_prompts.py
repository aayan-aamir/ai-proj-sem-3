import wave, subprocess, json, pathlib
import numpy as np
import imageio_ffmpeg
from pathlib import Path
from functools import lru_cache

both = "Both of you, write normally."
takes = {
'E-D2': (15, [
"Stripes, keep writing. Watch, stop writing and turn your head toward the other paper.", both,
"Watch, keep writing. Stripes, stop writing and turn your head toward the other paper.",
"Stripes, go back to writing. Watch, scratch your head briefly, then keep writing.",
"Stripes, keep writing. Watch, lean over toward the other paper.", both,
"Watch, keep writing. Stripes, lean over toward the other paper.",
"Watch, keep writing. Stripes, fix your hair briefly, then keep writing.",
"Stripes, keep writing. Watch, reach across to the other paper.", both,
"Watch, keep writing. Stripes, reach across to the other paper.", both,
"Stripes, keep writing. Watch, put both hands under the desk and look down.", both,
"Watch, keep writing. Stripes, put both hands under the desk and look down.", both,
"Both of you, stop writing and turn toward each other.", both]),
'E-E': (10, [
"Stripes, keep writing. Watch, scratch your head, then write.",
"Watch, keep writing. Stripes, stretch briefly, then write.",
"Stripes, keep writing. Watch, look up at the ceiling.",
"Watch, start writing. Stripes, fix your hair, then write.",
"Stripes, keep writing. Watch, turn your own page and write.",
"Watch, keep writing. Stripes, pick up a pen from the floor, then write.",
"Stripes, keep writing. Watch, rest your chin on your hand.",
"Watch, start writing. Stripes, adjust your seat, then write.", both]),
'E-F': (10, [
"Stripes, keep writing. Watch, look at the other paper with just your eyes. Keep your head still.", both,
"Watch, keep writing. Stripes, glance at the other paper twice.", both,
"Stripes, keep writing. Watch, turn your head slightly toward the other paper.", both])}
intro = ["Start your camera now.",
         "The person wearing a wristwatch is called Watch. The person with stripes on the sleeves is called Stripes.",
         "Wait until my voice stops before each change. Keep going until the next instruction is finished.",
         "Get ready. Clap once, then start writing. Three, two, one, clap."]
finish = "Finished. You can stop recording."
phrases = list(dict.fromkeys(intro+[finish]+[x for _,lines in takes.values() for x in lines]))
Path("words.json").write_text(json.dumps(phrases))
subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command", """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$reader = New-Object System.Speech.Synthesis.SpeechSynthesizer
$names = $reader.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
Write-Host $names
if ($names -contains 'Microsoft Zira Desktop') { $reader.SelectVoice('Microsoft Zira Desktop') }
$reader.Rate = -1
$words = Get-Content -Raw words.json | ConvertFrom-Json
$i=0
foreach($line in $words){
    $reader.SetOutputToWaveFile((Join-Path $pwd ("clip"+$i+".wav")))
    $reader.Speak($line)
    $reader.SetOutputToNull()
    $i++
}
$reader.Dispose()
"""], check=True)

exe=imageio_ffmpeg.get_ffmpeg_exe()
rate=24000
@lru_cache(None)
def speak(line):
    raw=subprocess.check_output([exe,"-v","error","-i",f"clip{phrases.index(line)}.wav","-ac","1","-ar",str(rate),"-f","f32le","-"])
    a=np.frombuffer(raw,dtype='<f4')
    active=np.flatnonzero(abs(a)>.0015)
    a=a[max(0,active[0]-960):active[-1]+960]
    return .87*a/abs(a).max()

Path("audio").mkdir(exist_ok=True)
for name,(step,lines) in takes.items():
    length=30+step*len(lines)
    lead=30
    track=np.zeros((lead+length+6)*rate,dtype="<f4")
    def place(start, samples):
        assert start>=0 and start+len(samples)<=len(track)
        assert not track[max(start-rate,0):start+len(samples)+rate].any()
        track[start:start+len(samples)] = samples
    cursor=rate//2
    for phrase in intro[:-1]:
        samples=speak(phrase)
        place(cursor,samples)
        cursor+=len(samples)+int(1.35*rate)
    for idx, phrase in enumerate([intro[-1]]+lines):
        end=lead+(0 if idx==0 else 30+(idx-1)*step)
        samples=speak(phrase)
        place(end*rate-len(samples),samples)
        print(name,end-lead,round(len(samples)/rate,2),phrase)
    place((lead+length)*rate,speak(finish))
    dest=f"audio/{name}.mp3"
    subprocess.run([exe,"-v","error","-y","-f","f32le","-ar",str(rate),"-ac","1","-i","-","-codec:a","libmp3lame","-q:a","4",dest],input=track.tobytes(),check=True)
    decoded=np.frombuffer(subprocess.check_output([exe,"-v","error","-xerror","-i",dest,"-f","f32le","-"]),dtype="<f4")
    assert abs(len(decoded)-len(track))<rate//10
    for i in range(len(lines)+1):
        end=(lead+(0 if i==0 else 30+(i-1)*step))*rate
        assert abs(decoded[end-rate:end]).max()>.05
        assert abs(decoded[end+rate//10:end+rate]).max()<.01
    print("Audio checked",dest,len(decoded)/rate,flush=True)
