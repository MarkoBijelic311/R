library(ggplot2)
library(caret)
library(rpart)
library(randomForest)
library(e1071)
library(dplyr)
library(nnet)

packages <- c("ggplot2","caret","rpart","randomForest","e1071","dplyr","nnet")
for(p in packages){
  if(!require(p, character.only=TRUE)) install.packages(p, repos="https://cran.r-project.org")
  library(p, character.only=TRUE)
}

set.seed(42)

mtcars_data <- mtcars

lin_model <- lm(mpg ~ wt + hp + disp, data=mtcars_data)
lin_pred <- predict(lin_model, mtcars_data)
lin_rmse <- sqrt(mean((lin_pred - mtcars_data$mpg)^2))

split_idx <- createDataPartition(mtcars_data$mpg, p=0.7, list=FALSE)
train_data <- mtcars_data[split_idx,]
test_data <- mtcars_data[-split_idx,]

tree_model <- rpart(mpg ~ wt + hp + disp, data=train_data)
tree_pred <- predict(tree_model, test_data)
tree_rmse <- sqrt(mean((tree_pred - test_data$mpg)^2))

rf_model <- randomForest(mpg ~ wt + hp + disp, data=train_data, ntree=50)
rf_pred <- predict(rf_model, test_data)
rf_rmse <- sqrt(mean((rf_pred - test_data$mpg)^2))

svm_model <- svm(mpg ~ wt + hp + disp, data=train_data)
svm_pred <- predict(svm_model, test_data)
svm_rmse <- sqrt(mean((svm_pred - test_data$mpg)^2))

set.seed(42)
kmeans_model <- kmeans(scale(mtcars_data[,c("mpg","hp","wt","disp")]), centers=3, nstart=20)
mtcars_clustered <- cbind(mtcars_data, Cluster=as.factor(kmeans_model$cluster))

cluster_plot <- ggplot(mtcars_clustered, aes(x=wt, y=mpg, color=Cluster)) +
  geom_point(size=3) + theme_minimal() +
  ggtitle("K-means Clustering of mtcars (mpg vs wt)")

q_table <- matrix(0, nrow=5, ncol=5)
alpha <- 0.1
gamma <- 0.9
epsilon <- 0.2
episodes <- 100
for(ep in 1:episodes){
  state <- sample(1:5,1)
  while(state != 5){
    if(runif(1) < epsilon) action <- sample(1:5,1) else action <- which.max(q_table[state,])
    reward <- ifelse(action==5, 10, -1)
    q_table[state,action] <- q_table[state,action] + alpha*(reward + gamma*max(q_table[action,]) - q_table[state,action])
    state <- action
  }
}

nn_model <- nnet(mpg ~ wt + hp + disp, data=train_data, size=3, linout=TRUE, trace=FALSE)
nn_pred <- predict(nn_model, test_data)
nn_rmse <- sqrt(mean((nn_pred - test_data$mpg)^2))

residual_plot <- ggplot(data.frame(Residuals=lin_model$residuals, Fitted=lin_model$fitted.values),
                        aes(x=Fitted, y=Residuals)) +
  geom_point(color="blue") + theme_minimal() +
  ggtitle("Residual Plot - Linear Regression")

rf_importance_plot <- ggplot(data.frame(Feature=rownames(importance(rf_model)), 
                                        Importance=importance(rf_model)[,1]),
                             aes(x=reorder(Feature, Importance), y=Importance)) +
  geom_bar(stat="identity", fill="darkgreen") + coord_flip() +
  theme_minimal() + ggtitle("Feature Importance - Random Forest")

cat("Linear Regression RMSE:", lin_rmse, "\n")
cat("Decision Tree RMSE:", tree_rmse, "\n")
cat("Random Forest RMSE:", rf_rmse, "\n")
cat("SVM RMSE:", svm_rmse, "\n")
cat("Neural Network RMSE:", nn_rmse, "\n")

print(cluster_plot)
print(residual_plot)
print(rf_importance_plot)
