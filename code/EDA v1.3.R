# Econometrics I - Final Project | EDA v1.3
library(here)
library(arrow)
library(dplyr)
library(ggplot2)
library(tidyr)
library(scales)
Final_Project <- here::here()
eda_output_dir <- file.path(Final_Project, 'output/02_eda')
stopifnot(dir.exists(eda_output_dir))
reviews_clean <- read_parquet(file.path(Final_Project,'data/clean/reviews_clean.parquet'))
products <- read.csv(file.path(Final_Project,'data/clean/products.csv'))
# Product-level split supplied by 01_clean_data.py.
# final_test: 0 = training, 1 = held-out test.
if (!'final_test' %in% names(reviews_clean)) stop('final_test is missing; update reviews_clean.parquet before running EDA.')
stopifnot(is.numeric(reviews_clean$final_test), all(reviews_clean$final_test %in% c(0, 1)))
stopifnot('product_id' %in% names(reviews_clean), !anyNA(reviews_clean$product_id), all(trimws(as.character(reviews_clean$product_id)) != ''))

# Keep the original numeric assignment and add readable labels for output.
reviews_clean <- reviews_clean %>% mutate(dataset_split = factor(final_test, levels=c(0,1), labels=c('Training','Test')))
train_data <- filter(reviews_clean, final_test == 0)
test_data <- filter(reviews_clean, final_test == 1)
stopifnot(nrow(train_data)>0, nrow(test_data)>0,
          nrow(train_data)+nrow(test_data)==nrow(reviews_clean))
overlapping_products <- intersect(unique(train_data$product_id), unique(test_data$product_id))
if (length(overlapping_products)>0) stop('Product overlap between training and test datasets.')
message('Product overlap: ', length(overlapping_products))
if (nrow(test_data)!=4567 || n_distinct(test_data$product_id)!=13) warning('Test split differs from the documented 4,567 reviews and 13 products; verify the cleaned dataset version.')
# Validate labels without modifying the cleaned files.
d <- train_data %>% mutate(neg = if_else(rating %in% 1:5 & neg %in% 0:1 & neg == as.integer(rating %in% 1:2), as.integer(neg), NA_integer_))
flags <- c('free_sample','mentions_skin_type','mentions_reaction','mentions_price','mentions_return')
write_table <- function(x, name) write.csv(x,file.path(eda_output_dir,paste0(name,'.csv')),row.names=FALSE)
save_plot <- function(p,name,w=9,h=5.5) ggsave(file.path(eda_output_dir,paste0(name,'.png')),p,width=w,height=h,dpi=300,bg='white')
theme_set(theme_minimal(base_size=12)+theme(plot.title=element_text(face='bold'),panel.grid.minor=element_blank()))
blue <- '#32658A'
count_table <- function(data,var) data %>% filter(!is.na(.data[[var]]), trimws(as.character(.data[[var]]))!='') %>% count(.data[[var]],name='Reviews',sort=TRUE) %>% mutate(Share=Reviews/sum(Reviews))
bar_count <- function(t,var,title,name,top=Inf,horizontal=FALSE){
 write_table(t,name)
 z <- head(t, min(nrow(t),top))
 p <- ggplot(z,aes(x=reorder(as.character(.data[[var]]),Reviews),y=Reviews))+geom_col(fill=blue)+scale_y_continuous(labels=comma)+labs(title=title,subtitle='Training reviews; nonmissing values',x=NULL,y='Reviews')
 if(horizontal) p <- p+coord_flip()
 save_plot(p,name)
}
rate_table <- function(data,var) data %>% filter(!is.na(.data[[var]]),trimws(as.character(.data[[var]]))!='',!is.na(neg)) %>% group_by(.data[[var]]) %>% summarise(Reviews=n(),Negative=sum(neg),Rate=mean(neg),.groups='drop')
rate_plot <- function(t,var,title,name){
 write_table(t,name)
 p <- ggplot(t,aes(x=.data[[var]],y=Rate))+geom_col(fill=blue)+scale_y_continuous(labels=percent,limits=c(0,1))+labs(title=title,subtitle='Training reviews with valid labels',x=NULL,y='Negative review rate')+theme(axis.text.x=element_text(angle=35,hjust=1))
 save_plot(p,name)
}
# A01: dataset overview
 dataset_summary <- data.frame(Dataset=c('Full Dataset','Training','Test'),Observations=c(nrow(reviews_clean),nrow(train_data),nrow(test_data)),Variables=c(ncol(reviews_clean),ncol(train_data),ncol(test_data)))
write_table(dataset_summary,'A01_Dataset_Summary')
# A02: product-level split validation and review shares
split_validation <- reviews_clean %>% group_by(dataset_split) %>% summarise(Reviews=n(),Products=n_distinct(product_id),.groups='drop') %>% mutate(Share=Reviews/sum(Reviews),Product_Overlap=length(overlapping_products))
write_table(split_validation,'A02_Split_Validation')
print(split_validation)
# B01: source URL (not present in current clean data)
if('source_url' %in% names(d)) bar_count(count_table(d,'source_url'),'source_url','Top 10 source URLs','B01_Source_URL_Distribution',10,TRUE) else message('B01 skipped: source_url absent from cleaned reviews.')
# B02: star ratings
rating_distribution <- d %>% filter(rating %in% 1:5) %>% count(rating,name='Reviews') %>% complete(rating=1:5,fill=list(Reviews=0)) %>% mutate(Share=Reviews/sum(Reviews))
write_table(rating_distribution,'B02_Star_Rating_Distribution')
save_plot(ggplot(rating_distribution,aes(factor(rating),Reviews))+geom_col(fill=blue)+scale_y_continuous(labels=comma)+labs(title='Star rating distribution',subtitle='Training reviews',x='Stars',y='Reviews'),'B02_Star_Rating_Distribution')
# B03: negative vs nonnegative
outcome <- d %>% filter(!is.na(neg)) %>% mutate(Class=factor(if_else(neg==1,'Negative (1-2)','Nonnegative (3-5)'),levels=c('Negative (1-2)','Nonnegative (3-5)'))) %>% count(Class,name='Reviews',.drop=FALSE) %>% mutate(Share=Reviews/sum(Reviews))
write_table(outcome,'B03_Negative_Review_Distribution')
save_plot(ggplot(outcome,aes(Class,Share))+geom_col(fill=blue)+geom_text(aes(label=percent(Share,accuracy=.1)),vjust=-.4)+scale_y_continuous(labels=percent,limits=c(0,1.1))+labs(title='Negative versus nonnegative reviews',subtitle='Training reviews with valid labels',x=NULL,y='Share of reviews'),'B03_Negative_Review_Distribution')
# B04-B06: concentration and category
bar_count(count_table(d,'brand'),'brand','Top 10 brands by review count','B04_Brand_Distribution',10,TRUE)
product_counts <- d %>% filter(!is.na(product_id),product_id!='') %>% group_by(product_id) %>% summarise(Product=first(product_name),Reviews=n(),.groups='drop') %>% mutate(Label=paste0(substr(Product,1,55),' (',product_id,')'),Share=Reviews/sum(Reviews)) %>% arrange(desc(Reviews))
bar_count(product_counts,'Label','Top 10 products by review count','B05_Product_Distribution',10,TRUE)
save_plot(ggplot(product_counts,aes(Reviews))+geom_histogram(bins=40,fill=blue,color='white')+labs(title='Reviews per product',subtitle='Products represented in training reviews',x='Reviews per product',y='Products'),'B05_Reviews_Per_Product_Histogram')
bar_count(count_table(d,'cat1'),'cat1','Product category distribution','B06_Category_Distribution',horizontal=TRUE)
write_table(count_table(d,'category'),'B06_Detailed_Category_Distribution')
# C01: negative rate by broad category
rate_plot(rate_table(d,'cat1'),'cat1','Negative review rate by category','C01_Negative_Rate_by_Category')
# C02: unique training products, not review-weighted prices
training_products <- products %>% semi_join(distinct(d,product_id),by='product_id') %>% filter(is.finite(price),price>=0)
if(anyDuplicated(training_products$product_id)) stop('Duplicate product IDs in products.csv; inspect before price analysis.')
write_table(select(training_products,product_id,price),'C02_Product_Prices')
save_plot(ggplot(training_products,aes(price))+geom_histogram(bins=40,fill=blue,color='white')+labs(title='Product price distribution',subtitle='Unique training products with valid prices',x='Price (dataset units)',y='Products'),'C02_Product_Price_Distribution')
# C03: review-weighted quartile thresholds, preserving ties
valid_price <- d$price[is.finite(d$price)&d$price>=0]
if(length(valid_price)>0){
 cuts <- unique(as.numeric(quantile(valid_price,c(0,.25,.5,.75,1))))
 write_table(data.frame(Boundary=cuts),'C03_Price_Quartile_Boundaries')
 if(length(cuts)>1){
 priced <- d %>% mutate(Price_Band=cut(if_else(is.finite(price)&price>=0,price,NA_real_),breaks=cuts,include.lowest=TRUE,dig.lab=8))
 rate_plot(rate_table(priced,'Price_Band'),'Price_Band','Negative review rate by price band','C03_Negative_Rate_by_Price_Quartile')
 } else message('C03 skipped: all valid prices identical.')
}
# D01-D02: review length
words <- d %>% filter(is.finite(n_words),n_words>=0)
write_table(words %>% summarise(Reviews=n(),Mean=mean(n_words),Median=median(n_words),SD=sd(n_words),Min=min(n_words),Max=max(n_words)),'D01_Review_Word_Count')
save_plot(ggplot(words,aes(n_words))+geom_histogram(bins=50,fill=blue,color='white')+labs(title='Review word count distribution',subtitle='Training reviews',x='Words per review',y='Reviews'),'D01_Review_Word_Count')
by_rating <- filter(words,rating %in% 1:5)
write_table(by_rating %>% group_by(rating) %>% summarise(Reviews=n(),Mean=mean(n_words),Median=median(n_words),Q1=quantile(n_words,.25),Q3=quantile(n_words,.75),.groups='drop'),'D02_Review_Length_by_Rating')
save_plot(ggplot(by_rating,aes(factor(rating),n_words))+geom_boxplot(fill=blue,alpha=.65)+labs(title='Review length by star rating',subtitle='Training reviews; all outliers retained',x='Stars',y='Words per review'),'D02_Review_Length_by_Rating')
# D03: textual flags
flag_rates <- d %>% select(neg,all_of(flags)) %>% pivot_longer(-neg,names_to='Flag',values_to='Present') %>% filter(Present %in% 0:1,!is.na(neg)) %>% group_by(Flag,Present) %>% summarise(Reviews=n(),Negative=sum(neg),Rate=mean(neg),.groups='drop') %>% mutate(Status=if_else(Present==1,'Mention present','Mention absent'))
write_table(flag_rates,'D03_Negative_Rate_by_Textual_Flag')
save_plot(ggplot(flag_rates,aes(Flag,Rate,fill=Status))+geom_col(position='dodge')+coord_flip()+scale_y_continuous(labels=percent,limits=c(0,1))+labs(title='Negative review rate by textual flag',subtitle='Training reviews with valid labels',x=NULL,y='Negative review rate',fill=NULL),'D03_Negative_Rate_by_Textual_Flag')
# E01: missing values including blank strings
missing_table <- function(x,label) data.frame(Dataset=label,Variable=names(x),Missing=sapply(x,function(v) sum(is.na(v)|(if(is.character(v)) trimws(v)=='' else FALSE))),Total=nrow(x),row.names=NULL) %>% mutate(Share=Missing/Total)
missing_summary <- bind_rows(missing_table(reviews_clean,'Full'),missing_table(train_data,'Training'),missing_table(test_data,'Test'),missing_table(products,'Products'))
write_table(missing_summary,'E01_Missing_Values')
save_plot(ggplot(filter(missing_summary,Dataset=='Training'),aes(reorder(Variable,Share),Share))+geom_col(fill=blue)+coord_flip()+scale_y_continuous(labels=percent)+labs(title='Missing values by variable',subtitle='Training reviews; NA and blank strings',x=NULL,y='Missing share'),'E01_Missing_Values',9,8)
# E02: predictor correlations; exclude labels, IDs and product aggregate ratings/counts
features <- c('n_chars','n_words','price',flags)
x <- as.data.frame(select(d,all_of(features)))
x[] <- lapply(x,function(v){v[!is.finite(v)]<-NA;v})
keep <- vapply(x,function(v) length(unique(v[!is.na(v)]))>1,logical(1))
if(sum(keep)>=2){
 cm <- cor(x[,keep,drop=FALSE],use='pairwise.complete.obs')
 ct <- as.data.frame(as.table(cm)); names(ct)<-c('Feature1','Feature2','Correlation')
 write_table(ct,'E02_Feature_Correlations')
 save_plot(ggplot(ct,aes(Feature1,Feature2,fill=Correlation))+geom_tile(color='white')+geom_text(aes(label=ifelse(is.na(Correlation),'NA',sprintf('%.2f',Correlation))),size=3)+scale_fill_gradient2(low='#B34A43',mid='white',high=blue,limits=c(-1,1),na.value='grey80')+labs(title='Predictor correlations',subtitle='Training reviews; pairwise complete Pearson correlations',x=NULL,y=NULL)+theme(axis.text.x=element_text(angle=45,hjust=1)),'E02_Feature_Correlations',10,8)
}
# F01: limited descriptive split comparison, not for model selection
split_summary <- function(x,label){
 valid <- x$rating %in% 1:5
 data.frame(Dataset=label,Reviews=nrow(x),Products=n_distinct(x$product_id,na.rm=TRUE),Brands=n_distinct(x$brand,na.rm=TRUE),Valid_Ratings=sum(valid),Negative_Rate=mean(x$rating[valid] %in% 1:2),Mean_Words=mean(x$n_words,na.rm=TRUE),Median_Words=median(x$n_words,na.rm=TRUE),Median_Review_Weighted_Price=median(x$price,na.rm=TRUE))
}
write_table(bind_rows(split_summary(train_data,'Training'),split_summary(test_data,'Test')),'F01_Train_Test_Comparison')
write_table(reviews_clean %>% count(dataset_split,cat1,name='Reviews') %>% group_by(dataset_split) %>% mutate(Share=Reviews/sum(Reviews)) %>% ungroup(),'F01_Category_Composition')
write_table(reviews_clean %>% group_by(dataset_split) %>% summarise(across(all_of(flags),~mean(.x[.x %in% 0:1])),.groups='drop'),'F01_Textual_Flag_Composition')
message('EDA finished. Output: ',eda_output_dir)
print(list.files(eda_output_dir))
