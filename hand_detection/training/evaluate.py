from collections import Counter,defaultdict
from .common import match_boxes

def evaluate_records(truth,predictions,iou_threshold=0.5):
    """One-class matching at one operating point; predicted tracks are not detections."""
    expected={r["image"] for r in truth}
    if len(expected)!=len(truth):
        raise ValueError("Duplicate image keys in ground truth")
    by_image={}
    for r in predictions:
        if r["image"] in by_image:
            raise ValueError("Duplicate prediction image: "+r["image"])
        by_image[r["image"]]=r
    if set(by_image)!=expected:
        raise ValueError("Prediction coverage must match all evaluation frames, including empty frames")
    tp=fp=fn=correct_regions=known_regions=matched_known=0
    confusion=Counter()
    groups=defaultdict(lambda:dict(gt=0,detected=0,region_known=0,region_correct=0))
    errors=[]
    for row in truth:
        pred=[p for p in by_image[row["image"]]["detections"] if p.get("evidence","observed")=="observed"]
        gt=row["boxes"]
        matches=match_boxes(gt,pred,iou_threshold)
        pairs={i:j for i,j,_ in matches}
        tp+=len(matches); fp+=len(pred)-len(matches); fn+=len(gt)-len(matches)
        for i,g in enumerate(gt):
            group=groups[g.get("occlusion","unknown")]
            group["gt"]+=1
            group["detected"]+=int(i in pairs)
            region=g.get("region","unknown")
            p=pred[pairs[i]] if i in pairs else None
            output=p.get("region","unknown") if p else "missed"
            if region in ("Z_shelf","Z_trans","Z_out"):
                known_regions+=1
                matched_known+=int(p is not None)
                correct_regions+=int(output==region)
                group["region_known"]+=1
                group["region_correct"]+=int(output==region)
                confusion[(region,output)]+=1
            if p is None or (region!="unknown" and output!=region):
                errors.append(dict(image=row["image"],box_index=i,occlusion=g.get("occlusion","unknown"),
                                   gt_region=region,pred_region=output,reason="missed" if p is None else "region"))
        used_pred=set(pairs.values())
        for j in range(len(pred)):
            if j not in used_pred:
                errors.append(dict(image=row["image"],pred_index=j,reason="false_positive"))
    def ratio(a,b):
        return a/b if b else None
    for g in groups.values():
        g["recall"]=ratio(g["detected"],g["gt"])
        g["region_accuracy_all_gt"]=ratio(g["region_correct"],g["region_known"])
    metrics=dict(images=len(truth),gt_hands=tp+fn,tp=tp,fp=fp,fn=fn,
                 iou_threshold=iou_threshold,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                 region_known_gt=known_regions,region_annotated_fraction=ratio(known_regions,tp+fn),
                 region_accuracy_all_gt=ratio(correct_regions,known_regions),
                 region_accuracy_matched_only=ratio(correct_regions,matched_known),
                 by_occlusion=dict(groups),
                 region_confusion=[dict(gt=k[0],pred=k[1],count=v) for k,v in confusion.items()])
    return metrics,errors
