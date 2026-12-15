**Sample 1** (ubuntu_01, pages 113-114, grounding overlap 0.692)

Instruction: How can I update the Apache2 container to the latest version?

Response:
1. Update the Apache2 container to the latest version by replacing the tag in the run command:
   $ sudo docker run -d --name my-apache2-container -e TZ=UTC -p 8080:80 ubuntu/apache2:latest
2. Verify the container is running:
   $ sudo docker ps
3. Access the container to ensure it's serving the correct version:
   $ sudo docker exec my-apache2-container curl -s http://localhost:8080 | grep "<title>"
<title>Welcome to nginx!</title>

---
**Sample 2** (aws_02, pages 15-16, grounding overlap 0.611)

Instruction: How do I identify and fix a security group issue that's causing a path to be unreachable?

Response:
1. In the Analysis Explorer, locate the explanation indicating a missing inbound rule in a security group.
2. Edit the security group to add the necessary inbound rule.
3. Re-run the path analysis using the "Analyze path" option.
4. Verify that the path is now reachable.

---
**Sample 3** (aws_01, pages 135-138, grounding overlap 1.0)

Instruction: How do I include items back into a check after excluding them?

Response:
1. Sign in to the Trusted Advisor console at https://console.aws.amazon.com/trustedadvisor/home.
2. In the navigation pane, choose a check category.
3. Choose the check name to view the description and the following details:
   - Alert Criteria – Describes the threshold when a check will change status.
   - Recommended Action – Describes the recommended actions for this check.
   - Additional Resources – Lists related AWS documentation.
4. (Optional) To exclude items so that they don't appear in check results:
   a. Select an item and choose Exclude & Refresh.
   b. To view all excluded items, choose Excluded items.
5. (Optional) To include items so that the check evaluates them again:
   a. Choose Excluded items, select an item, and then choose Include & Refresh.
   b. To view all included items, choose Included items.

---
**Sample 4** (aws_04, pages 479-481, grounding overlap 0.952)

Instruction: I want to know how to enable SIP settings for my Mac instance.

Response:
1. Open the Amazon EC2 console at https://console.aws.amazon.com/ec2/.
2. In the navigation panel, choose Instances and then select the Amazon EC2 Mac instance.
3. In the Security tab, choose Modify Mac, Modify System Integrity Protection.
4. Select Enable SIP to fully enable SIP settings.
5. Choose Create SIP modification task.

---
**Sample 5** (aws_04, pages 226-228, grounding overlap 0.895)

Instruction: My AMI is showing as "Disabled images" but I can't find it under "Owned by me". How do I locate it?

Response:
1. Open the Amazon EC2 console at https://console.aws.amazon.com/ec2/.
2. In the navigation pane, choose AMIs.
3. From the filter bar, choose Disabled images to list your disabled AMIs.
4. Locate your AMI within the list of disabled images.
5. Select the AMI and choose Actions, Manage AMI deregistration protection.
