#!/usr/bin/env python3
"""Render complete offline occlusion sequences with fixed, shared color scales."""
import argparse
import csv
import html
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np


METRIC_TITLES = ('Encoder feature MSE', 'Policy action MSE', 'Critic |delta mean Q|')
METHOD_TITLES = {'blur': '局部模糊遮挡', 'mean': '图像均值遮挡'}
WIDTH, HEIGHT, TILE = 1600, 460, 320


def annotate(canvas, text, xy, size=.6, color=(230, 230, 230)):
    cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def panel_frame(data, index, method, scales, episode):
    """Return RGB pixels; heatmap magnitude never rescaled per frame."""
    canvas = np.full((HEIGHT, WIDTH, 3), 23, np.uint8)
    step, time_s = int(data['steps'][index]), float(data['times_s'][index])
    inserted = any(r['start'] <= step < r['end'] for r in episode.get('annotation_ranges', [])
                   if r.get('label', 'inserted') == 'inserted')
    annotate(canvas, episode['id'], (12, 24), .61)
    annotate(canvas, f"Step {step} / {len(data['steps'])-1}   t={time_s:.3f}s   "
             f"fill={('blur', 'mean')[method]}   manual inserted={inserted}", (12, 51), .65)
    titles = ('Recorded camera + crop', 'Actual model input', *METRIC_TITLES)
    for col, title in enumerate(titles):
        annotate(canvas, title, (col*TILE+10, 79), .61)
    raw = data['raw_context'][index]
    canvas[126:366, :320] = raw
    image = cv2.resize(data['images'][index], (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    canvas[91:411, TILE:2*TILE] = image
    for metric in range(3):
        heat = data['heatmaps'][index, method, metric]
        limit = scales[method][metric]['vmax']
        normalized = np.clip(heat / max(limit, 1e-20), 0, 1)
        colors = cv2.cvtColor(cv2.applyColorMap(np.uint8(normalized*255), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(data['images'][index], .4, colors, .6, 0)
        x = (metric+2)*TILE
        canvas[91:411, x:x+TILE] = cv2.resize(overlay, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
        bar = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_INFERNO)
        bar = cv2.cvtColor(cv2.resize(bar, (TILE-20, 10)), cv2.COLOR_BGR2RGB)
        canvas[418:428, x+10:x+TILE-10] = bar
        annotate(canvas, f'0   fixed max {limit:.3g}', (x+10, 446), .52)
    annotate(canvas, 'Context only; no extra pixels', (10, 439), .49)
    annotate(canvas, '128 x 128, current frame', (TILE+10, 439), .51)
    return canvas


def encode_video(data, method, scales, episode, target):
    """Keep every input step with a millisecond VFR timeline and mapping."""
    durations = np.asarray(data['durations_s'], float)
    starts = np.r_[0., np.cumsum(durations)[:-1]]
    rounded = np.rint(np.r_[starts, durations.sum()]*1000).astype(np.int64)
    if np.any(np.diff(rounded) <= 0):
        raise ValueError('Video requires distinct frame timestamps at 1 ms resolution')
    with tempfile.TemporaryDirectory(prefix='.video-', dir=target.parent) as temporary:
        directory = Path(temporary)
        lines = ['ffconcat version 1.0']
        for index in range(len(durations)):
            image = panel_frame(data, index, method, scales, episode)
            filename = f'{index:06d}.png'
            if not cv2.imwrite(str(directory/filename), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError('Cannot save temporary video frame')
            lines.extend([f"file '{filename}'", 'option framerate 1000',
                          f'duration {(rounded[index+1]-rounded[index])/1000:.3f}'])
        lines.extend([f"file '{len(durations)-1:06d}.png'", 'option framerate 1000'])
        listing = directory/'frames.ffconcat'; listing.write_text('\n'.join(lines)+'\n')
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat',
                        '-safe', '0', '-i', str(listing), '-fps_mode', 'vfr', '-enc_time_base', '1:1000',
                        '-video_track_timescale', '1000', '-t', f'{(rounded[-1]+1)/1000:.3f}',
                        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', '-an', str(target)], check=True)
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
                            '-show_entries', 'frame=best_effort_timestamp_time:format=duration', '-of', 'json', str(target)],
                           check=True, capture_output=True, text=True)
    probe_data = json.loads(probe.stdout)
    times = [float(f['best_effort_timestamp_time']) for f in probe_data['frames']]
    if len(times) != len(starts)+1 or not np.allclose(times, rounded/1000, atol=1e-5):
        raise ValueError(f'Video frame/time mismatch: {target}')
    duration = float(probe_data['format']['duration'])
    if abs(duration-(rounded[-1]+1)/1000) > .0001:
        raise ValueError('Video final duration differs from source: '+str(target))
    return dict(source_frames=len(starts), video_frames=len(times), final_endpoint_duplicate_frames=1,
                source_duration_s=float(durations.sum()), video_duration_s=duration,
                maximum_timestamp_rounding_ms=float(np.max(np.abs(np.asarray(times[:-1])-starts))*1000),
                complete_step_sequence=True)


def make_trends(data, episode, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for k, ax in enumerate(axes):
        for method, label in enumerate(('Blur fill', 'Mean fill')):
            scores = data['patch_scores'][:, method, :, k]
            ax.plot(data['times_s'], scores.mean(axis=1), label=f'{label}: mean over patches', lw=1.3)
            ax.plot(data['times_s'], scores.max(axis=1), label=f'{label}: max patch', lw=.7, alpha=.5)
        for r in episode.get('annotation_ranges', []):
            selected = (data['steps'] >= r['start']) & (data['steps'] < r['end'])
            indices = np.flatnonzero(selected)
            if len(indices):
                first, last = indices[0], indices[-1]
                ax.axvspan(data['times_s'][first], data['times_s'][last]+data['durations_s'][last],
                           color='green', alpha=.1)
        ax.set_ylabel(METRIC_TITLES[k]);ax.grid(alpha=.25)
    axes[0].legend(fontsize=8, ncol=2)
    axes[-1].set_xlabel('Recorded observation time from first step (seconds)')
    fig.suptitle(episode['id']+'\nGreen shading = manually annotated insertion interval')
    fig.savefig(output, dpi=150);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args();root = args.input.resolve()
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise RuntimeError('ffmpeg and ffprobe required')
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest['status'] != 'completed' or manifest['methods'] != ['blur', 'mean']:
        raise ValueError('Require completed blur/mean sequence')
    loaded = []
    for episode in manifest['episodes']:
        with np.load(root/episode['data_file'], allow_pickle=False) as archive:
            data = dict(archive)
        count = episode['frames']
        if (data['heatmaps'].shape != (count, 2, 3, 128, 128)
                or not np.isfinite(data['heatmaps']).all()
                or np.any(data['durations_s'] <= 0)
                or np.any(np.diff(data['steps']) != 1)):
            raise ValueError('Invalid complete sequence: '+episode['id'])
        loaded.append(data)
    scales = []
    for method in range(2):
        metrics = []
        for k in range(3):
            values = np.concatenate([d['heatmaps'][:,method,k].ravel() for d in loaded])
            vmax = float(np.quantile(values, .995))
            metrics.append(dict(vmax=vmax,quantile=.995,global_max=float(values.max()),
                                saturated_fraction=float((values > vmax).mean())))
        scales.append(metrics)
    cards, reports, browser_data = [], [], []
    for episode, data in zip(manifest['episodes'], loaded):
        eid = episode['id'];out = root/eid;out.mkdir(exist_ok=True)
        report = dict(episode_id=eid, videos={})
        for method, name in enumerate(manifest['methods']):
            report['videos'][name] = encode_video(data, method, scales, episode, out/(name+'.mp4'))
        make_trends(data, episode, out/'trends.png')
        indices = list(np.linspace(0, len(data['steps'])-1, 6).astype(int))
        if episode.get('annotation_ranges'):
            start = episode['annotation_ranges'][0]['start']
            candidate = int(np.argmin(abs(data['steps']-start)))
            nearest = min(range(1,5), key=lambda k:abs(indices[k]-candidate))
            indices[nearest] = candidate;indices = sorted(set(indices))
        sheet = np.concatenate([panel_frame(data, i, 0, scales, episode) for i in indices], axis=0)
        cv2.imwrite(str(out/'keyframes.png'), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        starts = np.r_[0., np.cumsum(data['durations_s'])[:-1]]
        with (out/'frames.csv').open('w', newline='') as stream:
            writer=csv.writer(stream)
            fields=['step','recorded_time_s','video_time_s','duration_s','policy_action','recorded_action','mean_q']
            fields += [f'{m}_{metric}_{stat}' for m in manifest['methods'] for metric in manifest['metrics']
                       for stat in ('patch_mean','patch_max')]
            writer.writerow(fields)
            for i, step in enumerate(data['steps']):
                row=[int(step),float(data['times_s'][i]),float(np.round(starts[i],3)),float(data['durations_s'][i]),
                     json.dumps(data['actions'][i].tolist()),json.dumps(data['recorded_actions'][i].tolist()),float(data['q'][i])]
                row += [float(getattr(data['patch_scores'][i,m,:,k], stat)())
                        for m in range(2) for k in range(3) for stat in ('mean','max')]
                writer.writerow(row)
        browser_data.append(dict(id=eid,steps=data['steps'].tolist(),times=data['times_s'].tolist(),
                                 starts=np.round(starts,3).tolist(),ranges=episode.get('annotation_ranges',[])))
        reports.append(report)
        cards.append(f'''<section data-index="{len(cards)}"><h2>{html.escape(eid)}</h2>
<p>{len(data['steps'])} 个连续动作步，{data['durations_s'].sum():.3f} 秒。
<label>遮挡对照 <select class="method"><option value="blur">局部模糊</option><option value="mean">图像均值</option></select></label></p>
<video controls preload="metadata" src="{eid}/blur.mp4"></video>
<p><button class="prev">上一帧</button> <button class="next">下一帧</button> <span class="position"></span></p>
<input class="step" type="range" min="0" max="{len(data['steps'])-1}" value="0" step="1">
<p><a href="{eid}/blur.mp4">完整模糊遮挡视频</a> · <a href="{eid}/mean.mp4">完整均值遮挡视频</a> ·
<a href="{eid}/frames.csv">逐帧 CSV</a> · <a href="{html.escape(episode['data_file'])}">原始热力数组 NPZ</a></p>
<img src="{eid}/trends.png" alt="完整时域响应曲线">
<details><summary>展开全过程关键帧对照（完整逐帧过程见视频）</summary><img src="{eid}/keyframes.png" alt="关键帧对照"></details></section>''')
        print('RENDERED', eid, report['videos'], flush=True)
    (root/'render-report.json').write_text(json.dumps(dict(scales=scales,episodes=reports,
        timing='Every original action step, VFR at original durations, <=0.5ms rounding; one duplicate at final endpoint with 1ms padding; not every 30fps camera exposure',
        method='16x16 patch stride8; fixed scales across all episodes for each metric and fill',
        limitation='Occlusion sensitivity is not semantic recognition, attention probability, or proof of correct socket selection'),indent=2)+'\n')
    table=''.join('<tr><td>'+METHOD_TITLES[manifest['methods'][m]]+'</td><td>'+METRIC_TITLES[k]+
                  f'</td><td>{scales[m][k]["vmax"]:.5g}</td><td>{100*scales[m][k]["saturated_fraction"]:.3f}%</td></tr>'
                  for m in range(2) for k in range(3))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>共享编码器：完整插入过程热力图</title><style>
body{max-width:1600px;margin:24px auto;padding:0 20px;background:#f5f6f8;color:#222;font:17px/1.6 system-ui}
section{background:white;padding:20px;margin:24px 0;border-radius:12px}video,img{width:100%;height:auto}
input[type=range]{width:100%}button,select{font:inherit;padding:4px 10px}table{border-collapse:collapse}
td,th{padding:5px 14px;border:1px solid #ccd}h2{font-size:21px}a{color:#1453aa}</style>
<h1>当前共享编码器：完整插入过程的图像遮挡敏感性</h1>
<p>加载共享编码器 Critic 20,000 更新检查点；三条验证回合从首步到末步逐步计算、完整播放。左侧原图仅用于看场景，
真正输入模型的是第二列的 128×128 图像。所有机器人状态保持原记录值，没有控制机械臂。</p>
<p>第三列：遮挡后共享视觉编码器的 256 维特征 MSE。第四列：遮挡后确定性策略动作 MSE。
第五列：固定当前帧示教动作，遮挡前后在线双 Q 均值差的绝对值。颜色越亮，表示遮挡该区域引起的变化越大。
它不是 USB 检测、注意力概率或“已识别中间孔”的证据；夹爪、插头和背景都可能影响输出。</p>
<p>每种指标和填充方法采用跨三条回合统一的 99.5% 分位色标，超过上限的区域显示最亮色。
因此同列同方法可跨时刻比较，不能拿不同指标或不同填充的亮度直接比较。原始数值全部保留。
时间轴沿用动作步时间（约20 Hz），并非全部30 FPS相机曝光帧；视频只做不超过0.5毫秒的时间量化，无动作步抽帧。
结尾重复末帧一次并补1毫秒，确保最后一个动作步显示完整时长。</p>
<table><tr><th>填充</th><th>指标</th><th>统一色标上限</th><th>超过上限比例</th></tr>'''+table+'</table>'+''.join(cards)+'''
<p><a href="manifest.json">实验清单</a> · <a href="render-report.json">色标与逐帧时间核验</a></p>
<script>const episodes='''+json.dumps(browser_data)+''';
document.querySelectorAll('section').forEach(section=>{
 const d=episodes[Number(section.dataset.index)],v=section.querySelector('video'),r=section.querySelector('.step');
 const show=i=>{const step=d.steps[i],inserted=d.ranges.some(x=>step>=x.start&&step<x.end);
 section.querySelector('.position').textContent=`原始步 ${step} / ${d.steps.length-1} · 原始相对时间 ${d.times[i].toFixed(3)}s · 人工标注已插入：${inserted?'是':'否'}`;r.value=i;};
 const seek=i=>{i=Math.max(0,Math.min(d.steps.length-1,i));v.pause();v.currentTime=d.starts[i]+.0005;show(i);};
 r.addEventListener('input',()=>seek(Number(r.value)));section.querySelector('.prev').onclick=()=>seek(Number(r.value)-1);
 section.querySelector('.next').onclick=()=>seek(Number(r.value)+1);
 v.addEventListener('timeupdate',()=>{let i=0;while(i+1<d.starts.length&&d.starts[i+1]<=v.currentTime+.0001)i++;show(i);});
 section.querySelector('.method').onchange=e=>{const t=v.currentTime;v.src=d.id+'/'+e.target.value+'.mp4';v.addEventListener('loadedmetadata',()=>{v.currentTime=t;},{once:true});};show(0);
});</script></html>'''
    (root/'index.html').write_text(page)
    print('COMPLETE',root/'index.html',flush=True)


if __name__=='__main__':
    main()
