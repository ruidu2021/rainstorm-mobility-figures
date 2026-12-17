out <- normalizePath(commandArgs(TRUE)[1])
library(data.table)
library(fixest)
setFixest_nthreads(2)
d <- fread(file.path(out, "event_city_day_source.csv"))
d[, `:=`(process_day=paste(process,date), flow_reduction=-outflow_change, mix_gain=-destination_component,
          rainfall_reduction=-dose_change, rain_log=log1p(origin_rain), peak_log=log1p(origin_peak))]
means <- gradients <- sensitivity <- list()
for (label in c("main","strict")) {
 for (split in c("2023-24 development","2025 holdout")) {
  z <- d[definition==label & period==split]
  key <- paste(label,split)
  event_means <- z[, .(volume=mean(volume_component),mix=mean(destination_component),
                       total=mean(total_component),low=mean(low_flow_change),high=mean(high_flow_change)),by=process]
  set.seed(20261118L)
  draws <- replicate(3000, colMeans(event_means[sample.int(.N,.N,replace=TRUE), -1L], na.rm=TRUE))
  means[[key]] <- data.table(definition=label,period=split,processes=nrow(event_means),
      outcome=names(event_means)[-1L],estimate=colMeans(event_means[,-1L]),
      low=apply(draws,1,quantile,.025),high=apply(draws,1,quantile,.975))
  z <- z[, if (.N>1) .SD,by=process_day][, weight:=1/.N,by=process]
  for (measure in c("weighted_coverage","equal_destination_coverage")) {
   z[, cover10:=10*get(measure)]
   for (outcome in c("flow_reduction","mix_gain","rainfall_reduction")) {
    id <- paste(key,measure,outcome)
    f <- as.formula(paste(outcome,"~ cover10 + splines::ns(rain_log,3) + splines::ns(peak_log,3) | process_day"))
    fit <- feols(f,z,weights=~weight,vcov=~city+process,notes=FALSE)
    ci <- confint(fit,parm="cover10")
    gradients[[id]] <- data.table(definition=label,period=split,measure,outcome,estimate=coef(fit)[["cover10"]],
       low=ci[1,1],high=ci[1,2],n=nobs(fit),processes=uniqueN(z$process))
    if (label=="main" && split=="2025 holdout" && outcome!="rainfall_reduction") {
     sensitivity[[id]] <- rbindlist(lapply(unique(z$process), function(drop_id) {
      omitted <- feols(f,z[process!=drop_id],weights=~weight,notes=FALSE)
      data.table(measure,outcome,omitted_process=drop_id,estimate=coef(omitted)[["cover10"]])
     }))
    }
   }
  }
 }
}
for (name in c("means","gradients","sensitivity")) fwrite(rbindlist(get(name)),file.path(out,paste0("process_",name,".csv")))
