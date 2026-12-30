$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Drawing
$rows=Import-Csv 'homeostasis-results.csv'
$bmp=[Drawing.Bitmap]::new(1680,720)
$g=[Drawing.Graphics]::FromImage($bmp);$g.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias;$g.TextRenderingHint=[Drawing.Text.TextRenderingHint]::AntiAliasGridFit
function Color($hex){[Drawing.ColorTranslator]::FromHtml($hex)}
function Text([string]$s,[float]$x,[float]$y,[float]$size,[string]$hex='#232b32',[bool]$bold=$false){$style=if($bold){[Drawing.FontStyle]::Bold}else{[Drawing.FontStyle]::Regular};$font=[Drawing.Font]::new('Arial',$size,$style,[Drawing.GraphicsUnit]::Pixel);$brush=[Drawing.SolidBrush]::new((Color $hex));$g.DrawString($s,$font,$brush,$x,$y);$brush.Dispose();$font.Dispose()}
function Line([float]$x0,[float]$y0,[float]$x1,[float]$y1,[string]$hex='#bbc5cc',[float]$width=1,[bool]$dash=$false){$pen=[Drawing.Pen]::new((Color $hex),$width);if($dash){$pen.DashStyle=[Drawing.Drawing2D.DashStyle]::Dash};$g.DrawLine($pen,$x0,$y0,$x1,$y1);$pen.Dispose()}
$g.Clear((Color '#fafaf9'))
Text 'BrainGPT | Does rescuing activity rescue learning?' 58 30 36 '#1f2a33' $true
Text 'Five paired seeds • controlled dorsal threshold pilot • eight epochs on a four-symbol synthetic cycle' 60 79 20 '#4d5b67'
$modes=@('control','fixed low','adaptive');$colors=@('#48617a','#d18a23','#a74683')
for($i=0;$i -lt 3;$i++){$x=60+240*$i;Line $x 135 ($x+42) 135 $colors[$i] 5;Text $modes[$i] ($x+51) 126 17}
Line 785 135 829 135 '#59636b' 2 $true;Text 'uniform prediction' 839 126 17
Text 'Lines: means over five seeds' 1260 126 17 '#4d5b67'
$panels=@(
 @{key='eval_dorsal_silence_fraction';title='Dorsal silence';lo=0.;hi=.65;ticks=@(0.,.1,.2,.3,.4,.5,.6);pct=$true;baseline=$null},
 @{key='eval_accuracy';title='Top-1 accuracy';lo=.08;hi=.42;ticks=@(.1,.15,.2,.25,.3,.35,.4);pct=$true;baseline=.25},
 @{key='eval_bits_per_character';title='Predictive log loss';lo=1.8;hi=3.4;ticks=@(2.,2.4,2.8,3.2);pct=$false;baseline=2.}
)
for($j=0;$j -lt 3;$j++){
 $p=$panels[$j];$x=84+550*$j;$y=210;$w=465;$h=320
 Text $p.title $x ($y-35) 22 '#232b32' $true
 foreach($tick in $p.ticks){$ty=$y+$h*($p.hi-$tick)/($p.hi-$p.lo);Line $x $ty ($x+$w) $ty '#dbe0e4';$label=if($p.pct){'{0:0}%' -f ($tick*100)}else{'{0:0.0}' -f $tick};Text $label ($x-55) ($ty-7) 14 '#4d5b67'}
 foreach($e in @(0,2,4,6,8)){Text "$e" ($x+$w*$e/8-5) ($y+$h+7) 14 '#4d5b67'}
 Text 'Training epoch' ($x+170) ($y+$h+33) 16 '#4d5b67'
 Line $x ($y+$h) ($x+$w) ($y+$h) '#7d8993';Line $x $y $x ($y+$h) '#7d8993'
 if($null -ne $p.baseline){$ty=$y+$h*($p.hi-$p.baseline)/($p.hi-$p.lo);Line $x $ty ($x+$w) $ty '#59636b' 2 $true}
 for($i=0;$i -lt 3;$i++){
  $pts=@()
  for($e=0;$e -le 8;$e++){
   $vals=@($rows|Where-Object {$_.mode -eq $modes[$i] -and [int]$_.epoch -eq $e}|ForEach-Object {[double]$_.$($p.key)})
   $mean=($vals|Measure-Object -Average).Average
   $pt=[Drawing.PointF]::new([float]($x+$w*$e/8),[float]($y+$h*($p.hi-$mean)/($p.hi-$p.lo)))
   $pts += $pt
  }
  $pen=[Drawing.Pen]::new((Color $colors[$i]),3.5);$g.DrawLines($pen,[Drawing.PointF[]]$pts);$pen.Dispose()
  $brush=[Drawing.SolidBrush]::new((Color $colors[$i]));foreach($pt in $pts){$g.FillEllipse($brush,$pt.X-3.5,$pt.Y-3.5,7,7)};$brush.Dispose()
 }
}
Text 'Adaptive threshold cut silence in every seed (−20.39 percentage points vs control), but worsened prediction.' 60 610 21 '#232b32' $true
Text 'Final accuracy: control 24.06%, fixed low 24.30%, adaptive 21.41%. Final log loss: 2.371, 2.765, 2.987 bits/character.' 60 644 17
Text 'Uniform: 25%/2 bits. Smoothed bigram: 100%/0.033 bits (off-scale). Same grammar at evaluation, not unseen-language generalization.' 60 674 16 '#4d5b67'
$bmp.Save((Join-Path (Get-Location) 'homeostasis-results.png'),[Drawing.Imaging.ImageFormat]::Png);$g.Dispose();$bmp.Dispose()
