"""One-time NewsRec provisioning. Does not start a job or change GPU quotas."""
import json
import boto3

REGION = "ap-south-1"
ROLE = "NewsRecProcessing"
USER = "newsrec-render-control"


def policy(*statements):
    return json.dumps(dict(Version="2012-10-17", Statement=list(statements)))


def allow(action, resource, **extra):
    return dict(Effect="Allow", Action=action, Resource=resource, **extra)


def setup():
    session = boto3.Session(region_name=REGION)
    account = session.client("sts").get_caller_identity()["Account"]
    session.client("rds").describe_db_instances(DBInstanceIdentifier="newsrec-demo")
    iam = session.client("iam")
    iam.get_user(UserName=USER)
    s3 = session.client("s3")
    bucket = f"newsrec-processing-{account}-{REGION}"
    if bucket not in [b["Name"] for b in s3.list_buckets()["Buckets"]]:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration=dict(LocationConstraint=REGION))
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration=dict(
        BlockPublicAcls=True, IgnorePublicAcls=True, BlockPublicPolicy=True, RestrictPublicBuckets=True))
    s3.put_bucket_lifecycle_configuration(Bucket=bucket, LifecycleConfiguration=dict(Rules=[
        dict(ID="ExpireBootstraps", Filter=dict(Prefix="jobs/"), Status="Enabled", Expiration=dict(Days=1))]))
    jobs = f"arn:aws:sagemaker:{REGION}:{account}:processing-job/newsrec-v2c-*"
    objects = f"arn:aws:s3:::{bucket}"
    trust = policy(dict(Effect="Allow", Principal=dict(Service="sagemaker.amazonaws.com"),
                        Action="sts:AssumeRole", Condition=dict(StringEquals={"aws:SourceAccount":account},
                        ArnLike={"aws:SourceArn":f"arn:aws:sagemaker:{REGION}:{account}:*"})))
    try:
        role = iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=trust)["Role"]
    except iam.exceptions.EntityAlreadyExistsException:
        role = iam.get_role(RoleName=ROLE)["Role"]
        if role["AssumeRolePolicyDocument"] != json.loads(trust):
            raise ValueError("Unexpected existing role trust")
    iam.put_role_policy(RoleName=ROLE, PolicyName="NewsRecInput", PolicyDocument=policy(
        allow(["s3:GetBucketLocation","s3:ListBucket"],objects),
        allow("s3:GetObject",objects+"/jobs/*"),
        allow("ecr:GetAuthorizationToken","*"),
        allow(["ecr:BatchGetImage","ecr:GetDownloadUrlForLayer","ecr:BatchCheckLayerAvailability"],
              f"arn:aws:ecr:{REGION}:763104351884:repository/pytorch-training"),
        allow(["logs:CreateLogGroup","logs:CreateLogStream","logs:PutLogEvents","logs:DescribeLogStreams"],
              f"arn:aws:logs:{REGION}:{account}:log-group:/aws/sagemaker/ProcessingJobs*")))
    iam.put_user_policy(UserName=USER, PolicyName="NewsRecProcessingControl", PolicyDocument=policy(
        allow("iam:PassRole",role["Arn"],Condition=dict(StringEquals={"iam:PassedToService":"sagemaker.amazonaws.com"})),
        allow(["sagemaker:DescribeProcessingJob","sagemaker:StopProcessingJob"],jobs),
        allow("sagemaker:CreateProcessingJob",jobs,Condition={"ForAllValues:StringEquals":{
            "sagemaker:InstanceTypes":["ml.g4dn.xlarge"]}}),
        allow(["s3:PutObject","s3:DeleteObject","s3:GetObject"],objects+"/jobs/*"),
        allow(["s3:GetBucketLocation","s3:ListBucket"],objects),
        allow("servicequotas:GetServiceQuota",f"arn:aws:servicequotas:{REGION}:{account}:sagemaker/L-2F1EB012")))
    print("Private input bucket and processing roles ready")


if __name__ == "__main__":
    setup()
