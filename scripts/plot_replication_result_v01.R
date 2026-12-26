# Plot verified saved contrasts; base R only. No estimation, model or resampling.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1)
root <- normalizePath(args[[1]], mustWork=TRUE)
out <- file.path(root, "evidence", "figures")
d <- read.csv(file.path(out, "REPLICATION_REFERENCE_AUDIT_v01.csv"))
stopifnot(nrow(d)==8, identical(d$world, sprintf("world_%02d", 1:8)))
draw <- function() {
  par(mar=c(5.8,5.1,4.1,1.7), family="sans", las=1, xaxs="i")
  y <- 8:1
  plot(NA, xlim=c(-0.09,0.04), ylim=c(0.45,9.1), axes=FALSE, xlab="", ylab="")
  abline(h=y, col="#e8ecf0", lwd=0.8)
  abline(v=0, col="#7c8793", lty=2, lwd=1)
  segments(d$reference,y,d$audit,y,col="#abb5bf",lwd=2)
  points(d$reference,y,pch=16,cex=1.3,col="#176b9b")
  points(d$audit,y,pch=17,cex=1.3,col="#c66b12")
  axis(1,at=seq(-0.08,0.04,0.02),labels=sprintf("%+.2f",seq(-0.08,0.04,0.02)),col="#87929d",col.axis="#263440")
  axis(2,at=y,labels=sprintf("World %02d",1:8),tick=FALSE,col.axis="#263440")
  legend("topleft",legend=c("Paired reference (E - C)","Difference audit"),
         col=c("#176b9b","#c66b12"),pch=c(16,17),horiz=TRUE,bty="n",cex=0.88,x.intersp=0.8)
  title(main="Controlled exposure across eight worlds",line=2.3,cex.main=1.15,col.main="#172b3a")
  mtext("Negative reference = improvement; connecting lines show audit deviation",side=3,line=0.8,cex=0.81,col="#485765")
  mtext("Scaled MAE contrast",side=1,line=2.6,cex=1)
  mtext("Frozen exploratory batch; original development world excluded. No confidence intervals.",side=1,line=4.3,cex=0.72,col="#485765")
}
pdf(file.path(out,"REPLICATION_REFERENCE_AUDIT_v01.pdf"),width=8.6,height=5.5,useDingbats=FALSE)
draw();dev.off()
png(file.path(out,"REPLICATION_REFERENCE_AUDIT_v01.png"),width=1548,height=990,res=180,type=if(capabilities("cairo")) "cairo" else "quartz")
draw();dev.off()
