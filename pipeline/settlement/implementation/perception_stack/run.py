"""Video -> local perception text/JSONL -> instance tracks and review evidence."""
from pathlib import Path
import argparse
from perception.engine import configuration,analyze,replay

HERE=Path(__file__).resolve().parent
# Optional editable defaults; CLI arguments override these values.
VIDEO=None
ROI_JSON=None
OUTPUT=None
CONFIG=HERE/'configs/default.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,default=VIDEO,help='Source video')
    p.add_argument('--roi',type=Path,default=ROI_JSON,help='Cabinet/view-specific LabelMe container/exclude polygons')
    p.add_argument('--output',type=Path,default=OUTPUT,help='New empty output directory')
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--replay',type=Path,help='Replay frozen perception without loading models')
    p.add_argument('--replay-stride',type=int,default=1,help='Tracking-only stride robustness experiment; never renumber source frames')
    p.add_argument('--motion-mode',choices=['off','shadow','soft'],help='Motion diagnostics or optional soft SKU evidence weights')
    p.add_argument('--roi-weights',type=Path)
    p.add_argument('--hand-weights',type=Path)
    p.add_argument('--device',help='cuda, cuda:0 or cpu')
    p.add_argument('--session-complete',action='store_true',help='Explicit business assertion: video covers the complete transaction; EOF is not door-close evidence')
    p.add_argument('--perception-condition',choices=['actual_roi','oracle_roi'],help='Keep actual and oracle diagnostics separate; does not train or replace detectors')
    args=p.parse_args()
    if not args.output: p.error('--output is required or set OUTPUT at top of run.py')
    cfg=configuration(args.config)
    cfg.setdefault('strategy',{})
    if args.motion_mode: cfg.setdefault('visual_motion',{})['mode']=args.motion_mode
    if args.session_complete: cfg['strategy']['session_complete']=True
    if args.perception_condition: cfg['strategy']['perception_condition']=args.perception_condition
    for name,key in [('roi_weights','roi_weights'),('hand_weights','hand_weights')]:
        value=getattr(args,name)
        if value: cfg['assets'][key]=str(value.resolve())
    if args.device:
        cfg['inference']['device']=args.device
        cfg['inference']['detector_device']='cpu' if args.device=='cpu' else args.device.replace('cuda:','').replace('cuda','0')
    if args.replay:
        if args.video or args.roi: p.error('--replay cannot be combined with --video/--roi')
        replay(args.replay,args.output,cfg,args.replay_stride)
    else:
        if args.replay_stride!=1: p.error('--replay-stride requires --replay')
        if not args.video or not args.roi: p.error('--video and the correct view-specific --roi are required')
        analyze(args.video,args.roi,args.output,cfg)

if __name__=='__main__': main()

