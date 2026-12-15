"""Reproducible Phase 3 model comparison; freeze selection before test evaluation."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from app.models.pipeline import (SPECS, build_pipeline, chronological_partitions,
    regression_metrics, save_pipeline, sha256, train_pipeline, load_pipeline)

POLICY = {"metric":"row-weighted forward-validation MAE", "relative_tie_tolerance":.01,
          "simplicity_order":["crop_median","random_forest","xgboost"],
          "folds":[{"train_end":2018,"validation_years":[2019,2020]},
                   {"train_end":2020,"validation_years":[2021,2022]}],
          "test_years":[2023,2024], "refit":"All compared and serving models train through 2020 only"}


def candidates(task):
    return [
        {"id":"crop_median","algorithm":"crop_median","parameters":{}},
        {"id":"rf_depth10","algorithm":"random_forest","parameters":{"max_depth":10}},
        {"id":"rf_depth4","algorithm":"random_forest","parameters":{"max_depth":4}},
        {"id":"xgb_depth3","algorithm":"xgboost","parameters":{"max_depth":3,"n_estimators":150,"learning_rate":.05}},
        {"id":"xgb_depth5","algorithm":"xgboost","parameters":{"max_depth":5,"n_estimators":200,"learning_rate":.05}},
    ]


def choose_candidate(results):
    best = min(item["cv_MAE"] for item in results)
    eligible = [item for item in results if item["cv_MAE"] <= best*(1+POLICY["relative_tie_tolerance"])]
    return min(eligible, key=lambda item:(POLICY["simplicity_order"].index(item["algorithm"]),item["cv_MAE"],item["id"]))


def tune(frame, task):
    # The test partition cannot enter this function's model-selection inputs.
    if frame.year.max() > 2022:
        raise ValueError("Selection cannot receive final test rows")
    spec=SPECS[task]
    results=[]
    for config in candidates(task):
        folds=[]
        for fold in POLICY["folds"]:
            train=frame[frame.year<=fold["train_end"]]
            valid=frame[frame.year.isin(fold["validation_years"])]
            if train.empty or valid.empty:
                raise ValueError("Empty chronological fold")
            model=build_pipeline(task,config["algorithm"],config["parameters"],train.crop.nunique())
            start=perf_counter()
            model.fit(train[spec["features"]],train[spec["target"]])
            seconds=perf_counter()-start
            predicted=model.predict(valid[spec["features"]])
            if not np.isfinite(predicted).all() or (predicted<0).any():
                raise ValueError("Invalid candidate predictions")
            folds.append({**fold,"train_rows":len(train),"validation_rows":len(valid),
                          "fit_seconds":seconds,"metrics":regression_metrics(valid[spec["target"]],predicted)})
        score=sum(f["metrics"]["MAE"]*f["validation_rows"] for f in folds)/sum(f["validation_rows"] for f in folds)
        results.append({**config,"cv_MAE":score,"folds":folds})
        print(f"{task} {config['id']}: forward-validation MAE={score:.6f}",flush=True)
    return results


def grouped_metrics(data, predicted, target, group):
    working=data[[group,target]].copy()
    working["prediction"]=predicted
    return {str(name):{"rows":len(rows),**regression_metrics(rows[target],rows.prediction.to_numpy())}
            for name,rows in working.groupby(group,sort=True)}


def latency(model, features):
    model.predict(features.iloc[:1])
    single=[]
    for _ in range(30):
        start=perf_counter(); model.predict(features.iloc[:1]); single.append(perf_counter()-start)
    model.predict(features)
    batch=[]
    for _ in range(5):
        start=perf_counter(); model.predict(features); batch.append(perf_counter()-start)
    return {"single_row_median_ms":float(np.median(single)*1000),"single_row_repeats":30,
            "batch_median_seconds":float(np.median(batch)),"batch_rows":len(features),"batch_repeats":5,
            "scope":"Warm in-process complete pipeline prediction, not HTTP or database latency"}


def figures(task, records, predictions, test, target, out):
    cache = Path(tempfile.gettempdir()) / "crop-balance-matplotlib"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"figure.dpi":130,"font.size":9})
    names=list(records)
    units=SPECS[task]["units"]
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for axis,metric in zip(axes,("MAE","RMSE")):
        axis.bar(names,[records[n]["test_metrics"][metric] for n in names],color=["#64748b","#2563eb","#0f766e"])
        axis.set_title(f"{task}: test {metric}"); axis.set_ylabel(units); axis.tick_params(axis="x",rotation=12)
    fig.savefig(out/f"{task}_error_comparison.png"); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    # Deterministic visual subsample only; all rows contribute to numerical metrics.
    indices=np.linspace(0,len(test)-1,min(2000,len(test)),dtype=int)
    for axis,name in zip(axes,names):
        actual=test[target].to_numpy(); predicted=predictions[name]
        axis.scatter(actual[indices],predicted[indices],s=5,alpha=.25)
        high=max(float(actual.max()),float(predicted.max()))
        axis.plot([0,high],[0,high],color="black",linewidth=1)
        axis.set_title(name); axis.set_xlabel("Actual"); axis.set_ylabel("Predicted")
    fig.suptitle(f"{task}: reserved-test actual vs predicted ({units}); up to 2,000 points")
    fig.savefig(out/f"{task}_actual_vs_predicted.png"); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for name in names:
        axes[0].hist(test[target].to_numpy()-predictions[name],bins=60,histtype="step",label=name)
        years=records[name]["test_by_year"]
        axes[1].plot([int(y) for y in years],[v["MAE"] for v in years.values()],marker="o",label=name)
    axes[0].set_xlabel(f"Actual minus predicted ({units})"); axes[0].set_ylabel("Count"); axes[0].set_title("Test residuals")
    axes[1].set_title("Test MAE by year"); axes[1].set_xticks([2023,2024]); axes[1].set_ylabel(units)
    axes[0].legend(); axes[1].legend(); fig.suptitle(task)
    fig.savefig(out/f"{task}_residuals_and_years.png"); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
    for axis,name in zip(axes,("random_forest","xgboost")):
        importance=records[name]["feature_importance"]
        ordered=sorted(importance.items(),key=lambda pair:pair[1])
        axis.barh([k for k,v in ordered],[v for k,v in ordered])
        axis.set_title(name); axis.set_xlabel("Normalized model importance (not causal)")
    fig.suptitle(f"{task}: model-specific importances; scales are not directly comparable")
    fig.savefig(out/f"{task}_feature_importance.png"); plt.close(fig)


def run(output_dir=None, artifact_dir=None):
    output_dir=Path(output_dir or ROOT/"reports")
    artifact_dir=Path(artifact_dir or ROOT/"app/persisted_models")
    output_dir.mkdir(parents=True,exist_ok=True)
    sources={"demand":ROOT/"app/data/final_data.csv","yield":ROOT/"app/data/production_data.csv"}
    frames={}; selection={"frozen_before_test":True,"policy":POLICY,"tasks":{}}
    for task,source in sources.items():
        frame=pd.read_csv(source)
        partitions,summary=chronological_partitions(frame,task)
        history=pd.concat([partitions["train"],partitions["validation"]])
        choices=tune(history,task)
        families={name:min([c for c in choices if c["algorithm"]==name],key=lambda c:c["cv_MAE"])
                  for name in POLICY["simplicity_order"]}
        selected=choose_candidate(list(families.values()))
        selection["tasks"][task]={"data_sha256":sha256(source),"candidates":choices,
            "family_choices":families,"selected":selected,"partitions":summary}
        frames[task]=(frame,partitions)
    # Write the policy, choices and scores BEFORE any held-out prediction/metric calls.
    selection["frozen_at_utc"]=datetime.now(timezone.utc).isoformat()
    selection_path=output_dir/"model_selection.json"
    selection_path.write_text(json.dumps(selection,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    selection_hash=sha256(selection_path)
    report={"selection_sha256":selection_hash,"selection_policy":POLICY,"tasks":{},
        "environment":{"python":platform.python_version(),"os":platform.platform(),
                       "processor":platform.processor(),"threads_per_estimator":1,
                       "packages":{name:version(name) for name in ("scikit-learn","xgboost","numpy","pandas","joblib","matplotlib")}},
        "limitations":["Unverified requirement target and dataset provenance","Not an HTTP performance benchmark",
                       "Test scores do not change the frozen model selection","No comparison against legacy random-split scores"]}
    rows=[]
    with tempfile.TemporaryDirectory(prefix="crop-comparison-") as temporary:
        for task,source in sources.items():
            frame,partitions=frames[task]; spec=SPECS[task]; test=partitions["test"]
            choices=selection["tasks"][task]; selected=choices["selected"]["algorithm"]
            results={}; predictions={}
            for name,config in choices["family_choices"].items():
                model,metadata=train_pipeline(frame,task,source,name,config["parameters"])
                predicted=model.predict(test[spec["features"]])
                if not np.isfinite(predicted).all() or (predicted<0).any(): raise ValueError("Invalid test predictions")
                metrics=regression_metrics(test[spec["target"]],predicted)
                metadata.update(test_metrics=metrics,test_status="Evaluated after model selection was frozen",
                    selection={"policy":POLICY,"selection_file_sha256":selection_hash,"candidate_id":config["id"],
                               "cv_MAE":config["cv_MAE"],"selected":name==selected})
                timing=latency(model,test[spec["features"]])
                path=(artifact_dir/f"{task}.pkl") if name==selected else Path(temporary)/f"{task}_{name}.pkl"
                metadata=save_pipeline(model,metadata,path)
                reloaded,_=load_pipeline(path,task)
                np.testing.assert_allclose(predicted,reloaded.predict(test[spec["features"]]),rtol=0,atol=0)
                result={"candidate_id":config["id"],"selected":name==selected,"cv_MAE":config["cv_MAE"],
                    "validation_metrics":metadata["validation_metrics"],"test_metrics":metrics,
                    "test_by_crop":grouped_metrics(test,predicted,spec["target"],"crop"),
                    "test_by_year":grouped_metrics(test,predicted,spec["target"],"year"),
                    "training_seconds":metadata["training_seconds"],"inference":timing,
                    "artifact_bytes":metadata["artifact_bytes"],"hyperparameters":metadata["hyperparameters"],
                    "partitions":metadata["partitions"],"reload_predictions_match":True}
                regressor=model.named_steps["regressor"]
                result["feature_importance"]=(dict(zip(metadata["transformed_features"],map(float,regressor.feature_importances_)))
                                                 if hasattr(regressor,"feature_importances_") else {})
                results[name]=result; predictions[name]=predicted
                rows.append({"task":task,"algorithm":name,"selected":name==selected,"cv_MAE":config["cv_MAE"],
                    **{f"test_{k}":v for k,v in metrics.items()},"training_seconds":metadata["training_seconds"],
                    "single_row_median_ms":timing["single_row_median_ms"],"artifact_bytes":metadata["artifact_bytes"]})
                print(f"{task} {name}: test MAE={metrics['MAE']:.6f}; selected={name==selected}",flush=True)
            baseline=results["crop_median"]["test_metrics"]
            for result in results.values():
                result["test_error_reduction_vs_baseline_percent"]={metric:100*(baseline[metric]-result["test_metrics"][metric])/baseline[metric]
                    if baseline[metric] else None for metric in ("MAE","RMSE")}
            report["tasks"][task]={"selected_algorithm":selected,"results":results,"data_sha256":sha256(source)}
            assert sha256(source)==choices["data_sha256"]
            figures(task,results,predictions,test,spec["target"],output_dir/"figures")
    assert sha256(selection_path)==selection_hash
    (output_dir/"model_metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    pd.DataFrame(rows).to_csv(output_dir/"model_comparison.csv",index=False)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--artifact-dir",type=Path)
    args=parser.parse_args()
    run(args.output_dir,args.artifact_dir)
