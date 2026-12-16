# Figure 1: empirical and population Tukey depth regions for a sample of
# n = 1000 points from the Gaussian distribution N(0, diag(1, 100)).
#
# Empirical regions: function TukeyRegion() of the R package TukeyRegion
# (Barber and Mozharovskyi; algorithm of Liu, Mosler and Mozharovskyi, 2019).
# Population regions: for N(0, diag(1, 100)), the region of depth >= a is the
# ellipse x1^2 + x2^2/100 <= qnorm(1 - a)^2.
#
# TukeyRegion has been archived on CRAN; it can be installed from the archive:
#   install.packages(c("rgl", "ddalpha", "bfp", "Rglpk", "Rcpp", "BH"))
#   install.packages("https://cran.r-project.org/src/contrib/Archive/TukeyRegion/TukeyRegion_0.1.6.3.tar.gz",
#                    repos = NULL, type = "source")

options(rgl.useNULL = TRUE)   # TukeyRegion loads rgl; no 3D window is needed
library(TukeyRegion)

# sample
n <- 1000
set.seed(20261213)
X <- cbind(rnorm(n, sd = 1), rnorm(n, sd = 10))

# depth levels a = k/n, where k is a number of sample points
k <- c(1, 60, 120, 240, 300, 350)
a <- k / n
cols <- c("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e")

# empirical region of depth >= k/n (a convex polygon)
emp_region <- function(k) {
  V <- TukeyRegion(X, k, retVertices = TRUE)$vertices
  V[chull(V), ]   # vertices in order around the polygon
}

# population region of depth >= a (an ellipse)
pop_region <- function(a) {
  q <- qnorm(1 - a)
  s <- seq(0, 2 * pi, length.out = 500)
  cbind(q * cos(s), 10 * q * sin(s))
}

emp <- lapply(k, emp_region)

# level written on a white background, at the top (side = 1) or bottom (side = -1) of the ellipse
label <- function(a, side) {
  y <- side * 10 * qnorm(1 - a)
  w <- strwidth(a, cex = 0.8)
  h <- strheight(a, cex = 0.8)
  rect(-0.7 * w, y - 0.6 * h, 0.7 * w, y + 0.6 * h, col = "white", border = NA)
  text(0, y, a, cex = 0.8)
}

# one panel: sample, regions number 'show', labels for regions number 'lab' on the given sides
panel <- function(xlim, ylim, show, lab, side, title) {
  plot(X, pch = 16, cex = 0.3, col = "grey70", xlim = xlim, ylim = ylim,
       xlab = expression(x[1]), ylab = expression(x[2]), las = 1, bty = "l")
  title(title, adj = 0, font.main = 1, cex.main = 1)
  for (i in show) {
    polygon(emp[[i]], border = cols[i], lwd = 1.6)
    lines(pop_region(a[i]), col = cols[i], lwd = 1.4, lty = 2)
  }
  for (j in seq_along(lab)) label(a[lab[j]], side[j])
}

fig_dir <- "figures"   # run from this folder
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
pdf(file.path(fig_dir, "TukeyContours_pop_emp.pdf"), width = 10, height = 4.6, pointsize = 14)
par(mfrow = c(1, 2), mar = c(4, 4, 2, 1))

panel(c(-5.5, 5.5), c(-42, 42), show = 1:6, lab = 1:3, side = c(1, 1, -1),
      title = "(a) all levels")
rect(-1.25, -8, 1.25, 8, lty = 3)   # window shown in panel (b)
legend("topleft", legend = a, col = cols, lwd = 2, title = "depth level", bty = "n", cex = 0.8)
legend("topright", legend = c("empirical", "population"), lty = c(1, 2), lwd = 1.5,
       bty = "n", cex = 0.8)

panel(c(-1.25, 1.25), c(-8, 8), show = 4:6, lab = 4:6, side = c(1, 1, 1),
      title = "(b) zoom: levels 0.24, 0.3, 0.35")

dev.off()
